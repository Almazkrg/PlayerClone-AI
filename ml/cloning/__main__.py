"""Fit pre-action policies for one source, select by validation, then score frozen test predictions."""
import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ml.cloning.policy import REAL_ROOT, ROOT, decode
from ml.clustering.profiles import build_profiles, lookup
from ml.features.cloning import FORMULAS, ROAD_FIELDS
from ml.storage import publish_directory, write_json

FEATURES = Path("data/processed/features/synthetic/pre_action")
CLUSTERS = Path("data/processed/clustering/synthetic/pre_action")
SPLITS = Path("data/local/phase2/splits.json")
OUTPUTS = {"synthetic": ROOT, "real": REAL_ROOT}


def inputs_for(source):
    """Feature, clustering and split locations; the synthetic ones are the originals."""
    if source == "synthetic":
        return FEATURES, CLUSTERS, SPLITS
    return (Path(f"data/processed/features/{source}/pre_action"),
            Path(f"data/processed/clustering/{source}/pre_action"),
            Path(f"data/local/phase2_{source}/splits.json"))
ACTIONS = ["steering", "throttle"]
PREVIOUS = {"previous_steering", "previous_throttle", "has_previous_action"}


def scores(y, pred):
    result = {"joint": float((y == pred).all(axis=1).mean())}
    for j, target in enumerate(ACTIONS):
        result[target] = dict(accuracy=accuracy_score(y[:, j], pred[:, j]),
                              macro_f1=f1_score(y[:, j], pred[:, j], labels=[-1, 0, 1],
                                                average="macro", zero_division=0),
                              confusion=confusion_matrix(y[:, j], pred[:, j], labels=[-1, 0, 1]).tolist())
    def distribution(a):
        return np.bincount((a[:, 0]+1)*3+a[:, 1]+1, minlength=9)/len(a)
    result["action_distribution_similarity"] = float(1 - .5 * abs(distribution(y)-distribution(pred)).sum())
    return result


def load_inputs(source="synthetic"):
    features, clusters, splits = inputs_for(source)
    frame = pd.read_csv(features/"cloning_features.csv")
    sessions = pd.read_csv(features/"behaviour_features.csv")
    manifest = json.loads(splits.read_text())
    for table in (frame, sessions):
        if (set(table.source) != {source} or set(table.session_id) != set(manifest["sessions"])
                or not table.session_id.map(manifest["sessions"]).eq(table.split).all()):
            raise ValueError("Phase 2 split or source mismatch")
    if (manifest["source"] != source or manifest["telemetry_format"] != "pre_action"
            or sessions.session_id.duplicated().any() or set(frame.telemetry_format) != {"pre_action"}
            or not frame.observation_line.eq(frame.target_line).all()
            or not frame.player_id.eq(frame.session_id.map(sessions.set_index("session_id").player_id)).all()):
        raise ValueError("Incompatible telemetry or session identity")
    cluster = joblib.load(clusters/"models.joblib")
    profiles = json.loads((clusters/"profiles.json").read_text())
    if profiles != build_profiles(cluster, sessions.sort_values("session_id").reset_index(drop=True)):
        raise ValueError("Stored profiles disagree with training sessions")
    per_session = session_profiles(sessions, profiles)
    profile_frame = pd.DataFrame(frame.session_id.map(per_session).tolist(), index=frame.index,
                                 columns=["profile_"+k for k in profiles["fields"]])
    return frame.join(profile_frame), profiles


def session_profiles(sessions, profiles):
    training = sessions[sessions.split.eq("train")]
    per_session = {}
    for row in sessions.itertuples():
        if row.split == "train":
            # A training target must never supply its own retrospective session profile.
            others = training[training.session_id.ne(row.session_id)]
            peers = others[others.player_id.eq(row.player_id)]
            pool = peers if len(peers) else others
            values = pool[profiles["fields"]].fillna(others[profiles["fields"]].median()).fillna(0)
            per_session[row.session_id] = values.mean().tolist()
        else:
            per_session[row.session_id] = list(lookup(profiles, row.player_id).values())
    return per_session


def run(output, source="synthetic", history_mode="auto"):
    """history_mode="never" drops previous commands from every candidate.

    People hold keys, so "repeat the last command" scores high offline; a policy
    built on it can copy its own last command forever once it drives itself.
    """
    frame, profiles = load_inputs(source)
    y = frame[ACTIONS].to_numpy(dtype=int)
    labels = (y[:, 0]+1)*3+y[:, 1]+1
    train, val, test = (frame.split.eq(k).to_numpy() for k in ("train","validation","test"))
    state = list(FORMULAS | ROAD_FIELDS)
    metrics = dict(validation={}, test={}, selection="Highest validation joint accuracy; ties prefer no history, then alphabetical model name.")
    if history_mode != "auto":
        metrics["history"] = "never: previous commands excluded from every candidate"
    frozen, timings = {}, {}
    with publish_directory(output) as dest:
        for family in ("rf", "mlp"):
            for personal in (False, True):
                name = ("personalized_" if personal else "general_")+family
                candidates = []
                metrics["validation"][name] = {}
                for history in ((False, True) if history_mode == "auto" else (False,)):
                    fields = [k for k in state if history or k not in PREVIOUS]
                    columns = fields + (["profile_"+k for k in profiles["fields"]] if personal else [])
                    x = frame[columns].to_numpy()
                    clf = (RandomForestClassifier(n_estimators=32, max_depth=12, min_samples_leaf=3,
                                                  random_state=42, n_jobs=1) if family == "rf" else
                           MLPClassifier(hidden_layer_sizes=(32,), max_iter=80, random_state=42,
                                         batch_size=128))
                    pipe = make_pipeline(StandardScaler(), clf).fit(x[train], labels[train])
                    score = float((pipe.predict(x[val]) == labels[val]).mean())
                    metrics["validation"][name]["history" if history else "no_history"] = score
                    candidates.append((score, not history, fields, columns, pipe))
                best, no_history, fields, columns, pipe = max(candidates, key=lambda c:c[:2])
                metrics["validation"][name].update(selected=best, uses_history=not no_history)
                bundle = dict(state_fields=fields, columns=columns, pipeline=pipe, profiles=profiles,
                              personalized=personal)
                joblib.dump(bundle, dest/(name+".joblib"))
                frozen[name] = columns, pipe
        metrics["winner"] = min(frozen, key=lambda n:(-metrics["validation"][n]["selected"], metrics["validation"][n]["uses_history"], n))
        predictions = {}
        for name, (columns, pipe) in frozen.items():
            x = frame.loc[test, columns].to_numpy()
            predictions[name] = decode(pipe.predict(x))
            times = []
            for i in np.linspace(0, len(x)-1, 100, dtype=int):
                start = perf_counter_ns()
                pipe.predict(x[i:i+1])
                times.append((perf_counter_ns()-start)/1e6)
            timings[name] = float(np.median(times))
        majority = [np.bincount(c+1, minlength=3).argmax()-1 for c in y[train].T]
        predictions["majority"] = np.tile(majority, (test.sum(), 1))
        predictions["previous"] = frame.loc[test, ["previous_steering","previous_throttle"]].to_numpy(dtype=int)
        for name, pred in predictions.items():
            result = scores(y[test], pred)
            result["per_player"] = {p:scores(y[test][idx], pred[idx]) for p,idx in
                                    frame.loc[test].groupby("player_id").indices.items()}
            metrics["test"][name] = result
        write_json(dest/"metrics.json", metrics)
    write_json(Path(output).with_suffix(".latency.json"), timings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("real", "synthetic"), default="synthetic")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--history", choices=("auto", "never"), default="auto",
                        help="auto: validation decides; never: state-only policies")
    args = parser.parse_args()
    run(args.output or OUTPUTS[args.source], args.source, args.history)
