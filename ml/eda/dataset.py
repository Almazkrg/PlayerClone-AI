"""Expose coverage and training-only views of verified Phase 2 artifacts."""
from ml.preprocessing.verified import read_verified


def read_dataset(raw, processed, source, mode):
    frame, pairs, quality = read_verified(raw, processed, source, mode)
    coverage = frame[["player_id", "session_id", "track_id", "segment_id", "timestamp", "dt", "split"]]
    train = frame.loc[frame.split == "train"].copy()
    return coverage, train, pairs.loc[pairs.split == "train", ["steering", "throttle"]].reset_index(drop=True), quality
