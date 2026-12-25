"""Validate, align and split one explicitly declared acquisition format and source."""
import argparse
from collections import Counter
import csv
from pathlib import Path

from ml.preprocessing.schema import EXTRA_STATE
from ml.preprocessing.align import PAIR_FIELDS, align
from ml.preprocessing.load import load_sessions
from ml.preprocessing.schema import POST, PRE
from ml.preprocessing.split import split_sessions
from ml.storage import publish_directory, write_json


def prepare(input_dir, output_dir, mode, source, seed=42, max_gap=0.15):
    if Path(output_dir).resolve().is_relative_to(Path(input_dir).resolve()):
        raise ValueError("Output must be outside the raw input directory.")
    rows, report = load_sessions(input_dir, mode, source, max_gap)
    pairs = list(align(rows, mode))
    assignments, insufficient = split_sessions(pairs, seed)
    eligible = {row["session_id"] for row in pairs}
    report["sessions_without_pairs"] = sorted({r["session_id"] for r in rows} - eligible)
    report["aligned_pairs"] = len(pairs)
    report["pairs_by_split"] = dict(Counter(assignments.get(p["session_id"], "unassigned")
                                             for p in pairs))
    extra = [k for k in EXTRA_STATE if rows and k in rows[0]]
    with publish_directory(output_dir) as directory:
        write_json(directory / "quality_report.json", report)
        write_json(directory / "splits.json", dict(seed=seed, source=source, telemetry_format=mode,
                                                    sessions=assignments, insufficient=insufficient))
        with (directory / "aligned.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=("source", "split", *PAIR_FIELDS, *extra))
            writer.writeheader()
            for row in pairs:
                writer.writerow(dict(row, source=source,
                                     split=assignments.get(row["session_id"], "unassigned")))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=(POST, PRE), required=True)
    parser.add_argument("--source", choices=("real", "synthetic"), required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-gap", type=float, default=0.15)
    args = parser.parse_args()
    result = prepare(args.input, args.output, args.mode, args.source, args.seed, args.max_gap)
    print(f"Rows: {result['rows']}, rejected: {result['rejected']}, pairs: {result['aligned_pairs']}")
