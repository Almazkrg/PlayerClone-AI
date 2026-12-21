"""Versioned acquisition contracts. Untagged data uses the legacy contract only."""
# Keep v1 readable when the game logger evolves.
TELEMETRY_FIELDS = (
    "player_id", "session_id", "track_id", "timestamp",
    "position_x", "position_y", "speed", "acceleration", "heading_angle",
    "sensor_left", "sensor_right", "sensor_front", "track_curvature",
    "previous_action", "steering", "throttle", "collision",
)

POST = "post_action"
PRE = "pre_action"
OBSERVATIONS = TELEMETRY_FIELDS[4:13]
TARGETS = ("steering", "throttle")
ACTIONS = {"neutral", "accelerate", "brake", "reverse"}
NUMERIC = ("timestamp", *OBSERVATIONS, *TARGETS, "collision")


def validate_header(header, mode):
    if mode not in (POST, PRE):
        raise ValueError(f"Unknown telemetry format: {mode}")
    fields = tuple(header or ())
    if mode == POST and fields in (TELEMETRY_FIELDS, TELEMETRY_FIELDS + ("episode_id",)):
        return
    if fields != TELEMETRY_FIELDS + ("episode_id", "telemetry_format"):
        raise ValueError(f"Unexpected CSV schema for {mode}: {fields}")
