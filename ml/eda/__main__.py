"""Produce a reproducible EDA report using an existing Phase 2 split."""
import argparse
from pathlib import Path

from ml.eda.dataset import read_dataset
from ml.eda.metrics import (action_counts, annotate_training, describe, grouped_behaviour,
                            ratio, session_coverage)
from ml.eda.plots import render
from ml.eda.report import DEFINITIONS, write_report
from ml.preprocessing.schema import POST, PRE
from ml.storage import publish_directory, write_json


def run_eda(raw, processed, output, source, mode):
    for path in (raw, processed):
        if Path(output).resolve().is_relative_to(Path(path).resolve()):
            raise ValueError("EDA output must be separate from input directories.")
    coverage, train, targets, quality = read_dataset(raw, processed, source, mode)
    train, threshold = annotate_training(train)
    sessions = session_coverage(coverage)
    players = grouped_behaviour(train, "player_id")
    tracks = grouped_behaviour(train, "track_id")
    cells = coverage.groupby(["player_id", "track_id"]).agg(
        sessions=("session_id", "nunique"), observations=("session_id", "size")).reset_index()
    split_rows = []
    for split in ("train", "validation", "test", "unassigned"):
        group = sessions[sessions.split == split]
        split_rows.append(dict(split=split, observations=int(group.observations.sum()),
                               sessions=len(group), aligned_pairs=quality["pairs_by_split"].get(split, 0)))
    overview = dict(sessions=len(sessions), players=coverage.player_id.nunique(), tracks=coverage.track_id.nunique(),
                    splits=split_rows, coverage=cells.to_dict("records"), quality=quality,
                    missing_values=sum(v for k, v in quality["reason_counts"].items() if k.startswith("missing:")),
                    actual_hz=ratio(sessions.intervals.sum(), sessions.interval_seconds.sum()),
                    span_s_min=float(sessions.observed_span_s.min()), span_s_max=float(sessions.observed_span_s.max()),
                    last_s_min=float(sessions.last_timestamp_s.min()), last_s_max=float(sessions.last_timestamp_s.max()))
    summary = dict(source=source, telemetry_format=mode, overview=overview, definitions=DEFINITIONS,
                   training=dict(observations=len(train), aligned_pairs=len(targets), descriptive=describe(train),
                                 recorded_actions=action_counts(train), aligned_targets=action_counts(targets),
                                 corner_curvature_threshold=threshold))
    players["split"] = tracks["split"] = "train"
    sessions = sessions.merge(grouped_behaviour(train, "session_id"), on="session_id", how="left",
                              validate="one_to_one")
    with publish_directory(output) as directory:
        for name, frame in (("player", players), ("track", tracks), ("session", sessions)):
            frame.assign(source=source, telemetry_format=mode).to_csv(directory / f"{name}_statistics.csv", index=False)
        summary["figures"] = render(directory, source, coverage, train, players)
        write_report(directory, summary, players, tracks)
        write_json(directory / "eda_summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "processed", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--source", choices=("real", "synthetic"), required=True)
    parser.add_argument("--mode", choices=(POST, PRE), required=True)
    args = parser.parse_args()
    result = run_eda(**vars(args))
    print(f"Training observations: {result['training']['observations']}; figures: {len(result['figures'])}")
