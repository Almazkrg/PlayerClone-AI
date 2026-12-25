"""Map observations to next-sample or same-frame targets within a segment."""
from ml.preprocessing.schema import EXTRA_STATE, OBSERVATIONS, POST, PRE, TARGETS

PAIR_FIELDS = ("player_id", "session_id", "track_id", "episode_id", "segment_id",
               "source_file", "observation_line", "target_line", "observation_timestamp",
               "target_timestamp", "telemetry_format", *OBSERVATIONS, *TARGETS)


def align(rows, mode):
    if mode not in (POST, PRE):
        raise ValueError("Explicit telemetry format required.")
    previous = None
    for row in rows:
        if row.get("telemetry_format", POST) != mode:
            raise ValueError("Alignment mode conflicts with acquisition contract.")
        observation = previous if mode == POST else row
        previous = row
        if observation is None:
            continue
        keys = ("player_id", "session_id", "track_id", "episode_id", "segment_id", "source_file")
        if any(observation.get(k) != row.get(k) for k in keys):
            continue
        pair = {k: observation.get(k) for k in keys}
        pair.update(observation_line=observation["source_line"], target_line=row["source_line"],
                    observation_timestamp=observation["timestamp"], target_timestamp=row["timestamp"],
                    telemetry_format=mode)
        pair.update({k: observation[k] for k in OBSERVATIONS})
        pair.update({k: row[k] for k in TARGETS})
        pair.update({k: observation[k] for k in EXTRA_STATE if k in observation})
        yield pair
