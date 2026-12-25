"""Read the Phase 2 contracts without recomputing the session partition."""
import csv
import json
from itertools import zip_longest
from pathlib import Path

import pandas as pd

from ml.preprocessing.schema import EXTRA_STATE
from ml.preprocessing.align import PAIR_FIELDS, align
from ml.preprocessing.load import load_sessions


def read_verified(raw, processed, source, mode):
    processed = Path(processed)
    quality = json.loads((processed / "quality_report.json").read_text(encoding="utf-8"))
    splits = json.loads((processed / "splits.json").read_text(encoding="utf-8"))
    for artifact in (quality, splits):
        if artifact["source"] != source or artifact["telemetry_format"] != mode:
            raise ValueError("Phase 2 source or alignment mode mismatch.")
    rows, current = load_sessions(raw, mode, source, quality["max_gap_seconds"])
    if source == "real" and any(row["player_id"].startswith("synthetic_player_") for row in rows):
        raise ValueError("Synthetic generator player ID in a dataset declared real.")
    if any(quality.get(k) != v for k, v in current.items()):
        raise ValueError("Raw inputs disagree with the Phase 2 quality report.")
    assignments = splits["sessions"]
    if set(assignments.values()) - {"train", "validation", "test"}:
        raise ValueError("Unknown session split.")
    pairs_by_split = {}
    eligible = set()
    pairs = []
    # Phase 2 stores pairs in acquisition order. Check provenance and content
    # so stale inputs or an edited split cannot silently change the analysis.
    extra = [k for k in EXTRA_STATE if rows and k in rows[0]]
    with (processed / "aligned.csv").open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != ("source", "split", *PAIR_FIELDS, *extra):
            raise ValueError("Unexpected Phase 2 aligned schema.")
        for pair, stored in zip_longest(align(rows, mode), reader):
            if pair is None or stored is None:
                raise ValueError("Aligned row count mismatch.")
            session = pair["session_id"]
            split = assignments.get(session, "unassigned")
            expected = dict(pair, source=source, split=split)
            if any(stored[k] != ("" if v is None else str(v)) for k, v in expected.items()):
                raise ValueError("Aligned data disagrees with raw observations or split manifest.")
            eligible.add(session)
            pairs_by_split[split] = pairs_by_split.get(split, 0) + 1
            pairs.append(dict(pair, split=split, source=source))
    unassigned = {sid for group in splits["insufficient"].values() for sid in group}
    if (eligible != set(assignments) | unassigned or unassigned.intersection(assignments)
            or pairs_by_split != quality["pairs_by_split"]
            or sum(pairs_by_split.values()) != quality["aligned_pairs"]):
        raise ValueError("Inconsistent Phase 2 session inventory.")
    if not pairs_by_split.get("train"):
        raise ValueError("No training pairs in the existing split. Collect eligible sessions first.")

    frame = pd.DataFrame(rows)
    frame["split"] = frame.session_id.map(assignments).fillna("unassigned")
    segments = frame.groupby(["session_id", "segment_id"], sort=False)
    frame["dt"] = segments.timestamp.diff()
    return frame, pd.DataFrame(pairs), quality
