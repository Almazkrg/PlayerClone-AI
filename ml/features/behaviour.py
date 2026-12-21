"""Retrospective session-track vectors and training-only clustering diagnostics."""
import pandas as pd

from ml.eda.metrics import annotate_observations, annotate_training, behaviour

META = ["player_id", "session_id", "track_id", "source", "split"]
# Order also sets the tie-break for the correlation screen.
FORMULAS = {
    "mean_abs_speed": "mean(|speed|), px/s",
    "acceleration_ratio": "count(throttle=1) / N",
    "braking_forward_ratio": "count(throttle=-1 and speed>0) / count(speed>0)",
    "neutral_throttle_ratio": "count(throttle=0) / N",
    "reverse_ratio": "count(speed<0) / N",
    "steering_changes_per_s": "changes within segments / sum(within-segment dt), 1/s",
    "steering_left_ratio": "count(steering=-1) / N",
    "steering_right_ratio": "count(steering=1) / N",
    "steering_neutral_ratio": "count(steering=0) / N",
    "collision_interval_ratio": "count(collision=1) / N",
    "mean_corner_abs_speed": "sum(|speed| in corners) / count(corners), px/s",
    "std_abs_speed": "sample std(|speed|), ddof=1, px/s",
    "mean_abs_acceleration": "mean(|acceleration|), px/s²",
    "median_abs_speed": "median(|speed|), px/s",
    "p75_abs_speed": "linear P75(|speed|), px/s",
    "p95_abs_speed": "linear P95(|speed|), px/s",
    "max_abs_speed": "max(|speed|), px/s",
    **{f"mean_sensor_{side}": f"mean(sensor_{side}), px" for side in ("front", "left", "right")},
}


def vectors(frame, source):
    train, threshold = annotate_training(frame.loc[frame.split == "train"])
    other = annotate_observations(frame.loc[frame.split != "train"], threshold)
    annotated = pd.concat([train, other]).assign(source=source)
    rows = []
    for keys, group in annotated.groupby(META, sort=True):
        values = behaviour(group)
        speed = group.absolute_speed
        values.update(median_abs_speed=speed.median(), std_abs_speed=speed.std(),
                      p75_abs_speed=speed.quantile(.75), p95_abs_speed=speed.quantile(.95),
                      mean_abs_acceleration=group.acceleration.abs().mean(),
                      neutral_throttle_ratio=group.throttle.eq(0).mean())
        for side in ("front", "left", "right"):
            values[f"mean_sensor_{side}"] = group[f"sensor_{side}"].mean()
        rows.append(dict(zip(META, keys)) | {key: values[key] for key in FORMULAS})
    return pd.DataFrame(rows), threshold


def screen(vectors):
    train = vectors.loc[vectors.split == "train", list(FORMULAS)]
    corr = train.corr()
    kept, excluded = [], {}
    for key in FORMULAS:
        if train[key].isna().any():
            excluded[key] = dict(reason="missing", count=int(train[key].isna().sum()))
        elif train[key].nunique() < 2:
            excluded[key] = dict(reason="constant")
        elif key == "steering_neutral_ratio":
            excluded[key] = dict(reason="1 - steering_left_ratio - steering_right_ratio")
        else:
            match = next((other for other in kept if abs(corr.loc[key, other]) >= .95), None)
            if match:
                excluded[key] = dict(reason="correlated", retained=match,
                                     pearson_r=corr.loc[key, match], n=len(train))
            else:
                kept.append(key)
    return dict(training_vectors=len(train), recommended=kept, excluded=excluded)
