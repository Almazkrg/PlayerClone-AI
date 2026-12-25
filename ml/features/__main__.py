"""Build retrospective behaviour vectors and causal cloning examples from Phase 2."""
import argparse
import json
from pathlib import Path

from ml.features import behaviour, cloning
from ml.preprocessing.schema import POST, PRE, TARGETS
from ml.preprocessing.verified import read_verified
from ml.storage import publish_directory, write_json

MISSING = {
    "braking_forward_ratio": "No positive-speed samples",
    "steering_changes_per_s": "No adjacent samples within a segment",
    "mean_corner_abs_speed": "No nonzero absolute curvature at or above the train P75",
    "std_abs_speed": "Fewer than two samples",
}


def table_quality(frame, inputs):
    return dict(rows=len(frame), columns=len(frame.columns), inputs=len(inputs),
                rows_by_split=frame.split.value_counts().to_dict(),
                missing=frame[list(inputs)].isna().sum().to_dict())


def run(raw, processed, source, mode, rolling_window=0, data_root=Path("data/processed/features"),
        report_root=Path("reports/features")):
    leaf = mode if not rolling_window else f"{mode}-rolling-{rolling_window}"
    data, report = (Path(root) / source / leaf for root in (data_root, report_root))
    for path in (data, report):
        if any(path.resolve().is_relative_to(Path(p).resolve()) for p in (raw, processed)):
            raise ValueError("Outputs must be separate from telemetry inputs")
    frame, pairs, _ = read_verified(raw, processed, source, mode)
    behaviours, threshold = behaviour.vectors(frame, source)
    examples = cloning.vectors(frame, pairs, mode, rolling_window)
    clone_fields = cloning.FORMULAS | (cloning.ROLLING if rolling_window else {})
    clone_fields.update({k: v for k, v in cloning.ROAD_FIELDS.items() if k in examples})
    diagnostics = behaviour.screen(behaviours)
    train = behaviours.loc[behaviours.split == "train"]
    tracks = train.groupby("track_id")[list(behaviour.FORMULAS)].agg(["mean", "count"])
    tracks.columns = ["_".join(parts) for parts in tracks.columns]
    dictionary = dict(source=source, telemetry_format=mode, rolling_window=rolling_window,
                      behaviour=dict(metadata=behaviour.META, inputs=behaviour.FORMULAS,
                                     sample_unit="One completed player-session-track; N = valid samples",
                                     ratios="Dimensionless unless per second; counts are sample weighted",
                                     corners="Nonzero absolute curvature >= train observation P75",
                                     aggregation="All means divide by the number of eligible samples",
                                     undefined=MISSING),
                      cloning=dict(metadata=cloning.META, inputs=clone_fields, targets=list(TARGETS),
                                   timing="Observation t; action t predicts t+1 in post_action. "
                                          "Action t-1 predicts t in pre_action.",
                                   cold_start="Absent prior action: both commands zero, has_previous_action=0",
                                   window="Current observation plus up to N-1 past observations within segment",
                                   missing="Only valid observations and aligned targets from Phase 2"))
    quality = dict(source=source, telemetry_format=mode, rolling_window=rolling_window,
                   corner_threshold=threshold, behaviour=table_quality(behaviours, behaviour.FORMULAS),
                   cloning=table_quality(examples, clone_fields), missing_reasons=MISSING,
                   clustering=diagnostics, train_track_means_and_counts=json.loads(tracks.to_json(orient="index")))
    quality["previous_command_baseline"] = {}
    for split, group in examples.groupby("split"):
        matches = [group["previous_" + k].eq(group[k]) for k in TARGETS]
        quality["previous_command_baseline"][split] = dict(
            rows=len(group), steering_accuracy=float(matches[0].mean()),
            throttle_accuracy=float(matches[1].mean()), joint_accuracy=float((matches[0] & matches[1]).mean()))
    lines = [f"# Feature Engineering · {source.upper()} · {mode}", "",
             f"Behaviour — {len(behaviours)} строк × {len(behaviours.columns)} колонок. "
             f"Cloning — {len(examples)} × {len(examples.columns)}. Rolling window — {rolling_window}.",
             "", f"Порог corner — {threshold:.8g} 1/px по train observations. "
             "Скорость в behaviour выражена через модуль. Collision ratio измеряет долю отмеченных интервалов.",
             "", "## Выбор признаков для clustering", "",
             f"Проверено {len(train)} train-векторов. Рекомендуемые поля в порядке приоритета:", "",
             *[f"- `{k}` — определён во всех train sessions, варьирует, |r| < 0,95 с ранее выбранными полями."
               for k in diagnostics["recommended"]], "", "Исключения по train:", ""]
    for name, item in diagnostics["excluded"].items():
        reason = item["reason"]
        if reason == "correlated":
            reason = f"Pearson r = {item['pearson_r']:.4f} с {item['retained']} при n = {item['n']}"
        elif reason == "missing":
            reason = f"нет значения в {item['count']} векторах"
        elif reason == "constant":
            reason = "постоянен на train"
        lines.append(f"- `{name}` — {reason}.")
    lines += ["", "## Влияние трассы", ""]
    for track, group in train.groupby("track_id"):
        lines.append(f"- {track} — {len(group)} векторов, средняя по векторам |speed| "
                     f"{group.mean_abs_speed.mean():.2f} px/s, corner speed определена в "
                     f"{group.mean_corner_abs_speed.count()} векторах.")
    lines += ["", "Геометрия трассы влияет на sensors, скорость и доступность corner samples. "
              "Сравнение игроков следует повторять внутри каждой трассы. Малое число sessions "
              "ограничивает устойчивость корреляций. Средние и число определённых значений каждого поля "
              "по трассам сохранены в quality report.",
              "", "В post_action скорость уже отражает команду. Forward braking учитывает только записи "
              "с положительной скоростью. Границы истории наследуются из Phase 2; reset без маркера "
              "может остаться незамеченным. На inference историю команд формирует сам агент."]
    if source == "synthetic":
        lines.append("Эти измерения характеризуют scripted controller; выводы о людях требуют real telemetry.")
    with publish_directory(data) as directory:
        behaviours.to_csv(directory / "behaviour_features.csv", index=False)
        examples.to_csv(directory / "cloning_features.csv", index=False)
        write_json(directory / "feature_dictionary.json", dictionary)
    with publish_directory(report) as directory:
        write_json(directory / "feature_quality_report.json", quality)
        (directory / "feature_engineering_report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    return quality


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--processed", required=True, type=Path)
    parser.add_argument("--source", choices=("real", "synthetic"), required=True)
    parser.add_argument("--mode", choices=(POST, PRE), required=True)
    parser.add_argument("--rolling-window", type=int, default=0)
    args = parser.parse_args()
    result = run(**vars(args))
    print(f"Behaviour: {result['behaviour']['rows']}, cloning: {result['cloning']['rows']}")
