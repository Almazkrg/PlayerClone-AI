"""Produce Phase 5–8 artifacts from the pre-action session table of one source."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import joblib
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from ml.clustering.models import fit, predict, transform
from ml.clustering.profiles import build_profiles
from ml.features.behaviour import META
from ml.storage import publish_directory, write_json

SPLITS = {"synthetic": Path("data/local/phase2/splits.json"),
          "real": Path("data/local/phase2_real/splits.json")}


def distance_summary(x, train):
    groups = {"within_player": [], "between_player": [], "same_track": [], "different_track": [],
              "different_player_same_track": [], "different_player_different_track": []}
    for i, j in combinations(range(len(train)), 2):
        same_player = train.player_id.iloc[i] == train.player_id.iloc[j]
        same_track = train.track_id.iloc[i] == train.track_id.iloc[j]
        distance = float(np.linalg.norm(x[i] - x[j]))
        groups["within_player" if same_player else "between_player"].append(distance)
        groups["same_track" if same_track else "different_track"].append(distance)
        if not same_player:
            groups["different_player_same_track" if same_track else "different_player_different_track"].append(distance)
    return {k: dict(pairs=len(v), mean=float(np.mean(v)) if v else None) for k, v in groups.items()}


def plot_coordinates(table, directory, source="synthetic"):
    fig = Figure(figsize=(10, 8), layout="constrained")
    for ax, key in zip(fig.subplots(2, 2).flat, ("player_id", "track_id", "kmeans", "gmm")):
        for label, part in table.groupby(key):
            ax.scatter(part.PC1, part.get("PC2", np.zeros(len(part))), label=str(label), alpha=.75)
        ax.set(xlabel="PC1", ylabel="PC2" if "PC2" in table else "Rank-one projection", title=key)
        ax.legend(fontsize=8)
    fig.suptitle(f"{source.capitalize()} sessions · all splits projected on training axes")
    fig.savefig(directory / "pca.png", dpi=140)


def run(features, splits, output, seed=42, source="synthetic"):
    frame = pd.read_csv(features).sort_values("session_id").reset_index(drop=True)
    manifest = json.loads(Path(splits).read_text())
    if (manifest["source"] != source or manifest["telemetry_format"] != "pre_action"
            or set(frame.source) != {source} or frame[META].isna().any().any()
            or frame.session_id.duplicated().any() or set(frame.split) != {"train", "validation", "test"}
            or dict(zip(frame.session_id, frame.split)) != manifest["sessions"]):
        raise ValueError(f"Expected one {source} pre-action row per assigned Phase 2 session")
    model, metrics = fit(frame, seed)
    profiles = build_profiles(model, frame)
    table = frame[META].join(predict(model, frame))
    train = frame[frame.split.eq("train")]
    metrics["distances_train"] = distance_summary(transform(model, train), train)
    player_means = pd.DataFrame(transform(model, train), index=train.player_id).groupby(level=0).mean()
    metrics["player_distances_train"] = [dict(players=[a, b], distance=float(np.linalg.norm(player_means.loc[a] - player_means.loc[b])))
                                         for a, b in combinations(player_means.index, 2)]
    metrics["ari_by_split"] = {s: adjusted_rand_score(g.kmeans, g.gmm) for s, g in table.groupby("split")}
    metrics["selection_rule"] = ("Maximize validation silhouette for K-Means, then training silhouette, then smaller k. "
                                 "Maximize validation mean log likelihood among converged GMMs, then minimize train BIC and k.")
    metrics["sizes"] = {k: pd.crosstab(table.split, table[k]).to_dict(orient="index") for k in ("kmeans", "gmm")}
    metrics["ari_with_track_train"] = {k: adjusted_rand_score(train.track_id, table.loc[train.index, k])
                                       for k in ("kmeans", "gmm")}
    centers, descriptions = [], []
    for name, scaled in (("kmeans", model["kmeans"].cluster_centers_), ("gmm", model["gmm"].means_)):
        raw = model["scaler"].inverse_transform(scaled)
        for i, center in enumerate(raw):
            centers.append(dict(method=name, cluster=i, **dict(zip(model["fields"], center))))
            extremes = np.argsort(-np.abs(scaled[i]))[:2]
            traits = ", ".join(f"{model['fields'][j]} {scaled[i,j]:+.2f} SD" for j in extremes)
            descriptions.append(f"- {name} {i} — {traits}")
    with publish_directory(output) as directory:
        joblib.dump(model, directory / "models.joblib")
        write_json(directory / "profiles.json", profiles)
        write_json(directory / "metrics.json", metrics)
        table.to_csv(directory / "assignments.csv", index=False)
        pd.DataFrame(centers).to_csv(directory / "centroids.csv", index=False)
        pd.DataFrame(model["pca"].components_.T, index=model["fields"],
                     columns=table.filter(regex="^PC").columns).to_csv(directory / "pca_loadings.csv", index_label="feature")
        plot_coordinates(table, directory, source)
        summary = [f"# {source.capitalize()} player profiles", "",
                   f"{len(train)} training sessions. Selected K-Means k={metrics['selected_k']} and "
                   f"diagonal GMM components={metrics['selected_components']}.", metrics["selection_rule"], "",
                   "Largest centroid deviations from the training mean", "", *descriptions, "",
                   "Training distances (mean Euclidean distance in standardized features)", ""]
        for key, item in metrics["distances_train"].items():
            summary.append(f"- {key} — {item['mean']} ({item['pairs']} pairs)")
        summary += ["", "Leave-one-training-session-out sensitivity with fixed scaling and feature selection", ""]
        for name, values in metrics["leave_one_session_out_ari"].items():
            summary.append(f"- {name} minimum ARI {min(values) if values else 'undefined'}")
        summary += ["", "Few sessions per driver and track limit stability. Low refit ARI indicates unstable assignments. "
                    "Track geometry can dominate driver similarity. Null metrics indicate insufficient distinct groups or pairs. "
                    + ("These scripted runs support no conclusions about human driving." if source == "synthetic"
                       else "Profiles describe only the people recorded here.")]
        (directory / "report.md").write_text("\n".join(summary) + "\n")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("real", "synthetic"), default="synthetic")
    parser.add_argument("--features", type=Path)
    parser.add_argument("--splits", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run(args.features or Path(f"data/processed/features/{args.source}/pre_action/behaviour_features.csv"),
        args.splits or SPLITS[args.source],
        args.output or Path(f"data/processed/clustering/{args.source}/pre_action"), args.seed, args.source)
