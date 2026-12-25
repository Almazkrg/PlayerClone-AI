"""One causal feature step shared by inference and offline extraction."""
from collections import deque
import math

import pandas as pd

from ml.preprocessing.schema import POST, PRE, TARGETS

META = ["player_id", "session_id", "track_id", "source", "split", "episode_id", "segment_id",
        "telemetry_format", "source_file", "observation_line", "target_line",
        "observation_timestamp", "target_timestamp"]
FORMULAS = {
    "speed": "signed velocity, px/s", "absolute_speed": "|speed|, px/s",
    "acceleration": "signed acceleration, px/s²",
    **{f"sensor_{side}": f"sensor_{side}, px" for side in ("front", "left", "right")},
    "sensor_difference": "sensor_left - sensor_right, px",
    "track_curvature": "local curvature, 1/px", "heading_sin": "sin(heading_angle in radians)",
    "heading_cos": "cos(heading_angle in radians)",
    "previous_steering": "last applied steering command, {-1,0,1}",
    "previous_throttle": "last applied throttle command, {-1,0,1}",
    "has_previous_action": "1 if previous action is available, else 0",
}
ROAD_FIELDS = {"sensor_front_left": "px", "sensor_front_right": "px",
              "heading_error": "radians", "distance_from_center": "signed px"}
ROLLING = {"rolling_abs_speed": "trailing mean(|speed|), px/s",
           "rolling_sensor_front": "trailing mean(sensor_front), px"}


class CausalExtractor:
    def __init__(self, window=0):
        if window < 0:
            raise ValueError("Rolling window must be nonnegative")
        self.history = deque(maxlen=window)
        self.segment = None

    def step(self, observation, segment, previous_action=None):
        if self.segment != segment:
            self.history.clear()
            self.segment = segment
        if "previous_steering" in observation:
            previous_action = observation["previous_steering"], observation["previous_throttle"]
        action = previous_action if previous_action is not None else (0, 0)
        row = {k: observation[k] for k in ("speed", "acceleration", "sensor_front", "sensor_left",
                                           "sensor_right", "track_curvature")}
        row.update(absolute_speed=abs(row["speed"]), sensor_difference=row["sensor_left"]-row["sensor_right"],
                   heading_sin=math.sin(observation["heading_angle"]), heading_cos=math.cos(observation["heading_angle"]),
                   previous_steering=action[0], previous_throttle=action[1],
                   has_previous_action=int(previous_action is not None))
        row.update({k: observation[k] for k in ROAD_FIELDS if k in observation})
        if self.history.maxlen:
            self.history.append((row["absolute_speed"], row["sensor_front"]))
            speeds, distances = zip(*self.history)
            row.update(rolling_abs_speed=sum(speeds)/len(speeds),
                       rolling_sensor_front=sum(distances)/len(distances))
        return row


def vectors(frame, pairs, mode, window=0):
    if mode not in (PRE, POST) or set(pairs.telemetry_format) != {mode}:
        raise ValueError("Alignment mode mismatch")
    states = {}
    extractor = CausalExtractor(window)
    previous = None
    for obs in frame.to_dict("records"):
        segment = (obs["session_id"], obs["segment_id"])
        if segment != extractor.segment:
            previous = None
        applied = (obs["steering"], obs["throttle"])
        previous_action = applied if mode == POST else previous
        states[obs["source_file"], obs["source_line"]] = extractor.step(obs, segment, previous_action)
        previous = applied
    features = [states[file, line] for file, line in zip(pairs.source_file, pairs.observation_line)]
    return pd.concat([pairs[META].reset_index(drop=True), pd.DataFrame(features),
                      pairs[list(TARGETS)].reset_index(drop=True)], axis=1)
