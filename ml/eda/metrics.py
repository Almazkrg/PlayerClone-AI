"""Coverage, train-only descriptive statistics and recording-time behaviour."""
import pandas as pd

STAT_FIELDS = ("speed", "absolute_speed", "acceleration", "sensor_front", "sensor_left",
               "sensor_right", "track_curvature", "steering", "throttle")


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def session_coverage(coverage):
    sessions = []
    for sid, group in coverage.groupby("session_id"):
        elapsed = group.dt.sum()
        sessions.append(dict(session_id=sid, player_id=group.player_id.iloc[0],
                             split=group.split.iloc[0], observations=len(group),
                             tracks=group.track_id.nunique(), segments=group.segment_id.nunique(),
                             last_timestamp_s=group.timestamp.max(),
                             observed_span_s=group.timestamp.max() - group.timestamp.min(),
                             interval_seconds=elapsed, intervals=group.dt.count(),
                             actual_hz=ratio(group.dt.count(), elapsed)))
    return pd.DataFrame(sessions)


def describe(train):
    result = {}
    for key in (*STAT_FIELDS, "sensor_front_left", "sensor_front_right", "heading_error",
                "distance_from_center", "previous_steering", "previous_throttle"):
        if key not in train:
            continue
        values = train[key]
        result[key] = dict(count=len(values), mean=float(values.mean()), median=float(values.median()),
                           std=float(values.std()) if len(values) > 1 else None,
                           min=float(values.min()), max=float(values.max()))
        for percentile in (5, 25, 75, 95):
            result[key][f"p{percentile}"] = float(values.quantile(percentile / 100))
    return result


def action_counts(data):
    return {key: {str(v): int((data[key] == v).sum()) for v in (-1, 0, 1)}
            for key in ("steering", "throttle")}


def annotate_training(train):
    if set(train.split) != {"train"}:
        raise ValueError("Behavioural analysis requires training sessions only.")
    threshold = float(train.track_curvature.abs().quantile(0.75))
    return annotate_observations(train, threshold), threshold


def annotate_observations(frame, threshold):
    frame = frame.copy()
    frame["absolute_speed"] = frame.speed.abs()
    last = frame.groupby(["session_id", "segment_id"], sort=False).steering.shift()
    frame["steering_changed"] = last.notna() & frame.steering.ne(last)
    frame["corner"] = frame.track_curvature.abs().gt(0) & frame.track_curvature.abs().ge(threshold)
    return frame


def behaviour(group):
    forward = group.speed.gt(0)
    braking = forward & group.throttle.eq(-1)
    corners = group.loc[group.corner, "absolute_speed"]
    seconds = group.dt.sum()
    counts = dict(samples=len(group), forward_samples=int(forward.sum()),
                  braking_forward_samples=int(braking.sum()), corner_samples=len(corners),
                  collision_intervals=int(group.collision.sum()), steering_changes=int(group.steering_changed.sum()),
                  steering_interval_s=float(seconds))
    return dict(**counts, mean_abs_speed=float(group.absolute_speed.mean()),
                max_abs_speed=float(group.absolute_speed.max()),
                acceleration_ratio=float(group.throttle.eq(1).mean()),
                braking_forward_ratio=ratio(braking.sum(), forward.sum()),
                reverse_ratio=float(group.speed.lt(0).mean()),
                steering_left_ratio=float(group.steering.eq(-1).mean()),
                steering_neutral_ratio=float(group.steering.eq(0).mean()),
                steering_right_ratio=float(group.steering.eq(1).mean()),
                steering_changes_per_s=ratio(counts["steering_changes"], seconds),
                collision_interval_ratio=float(group.collision.mean()),
                mean_corner_abs_speed=float(corners.mean()) if len(corners) else None)


def grouped_behaviour(train, key):
    return pd.DataFrame([{key: label, **behaviour(group)} for label, group in train.groupby(key)])
