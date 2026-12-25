"""Render the measured overview and train-only EDA in Russian Markdown."""

import pandas as pd

DEFINITIONS = {
    "samples": "Число валидных строк в рассматриваемой группе train.",
    "speed / absolute_speed": "Signed velocity в px/s сохраняет знак reverse. Absolute speed равна |speed|.",
    "mean_abs_speed / max_abs_speed": "Сумма |speed| / samples и максимум |speed| по тем же строкам.",
    "acceleration_ratio": "Число команд throttle = +1 / samples. Это доля нажатий газа.",
    "braking_forward_ratio": "Строки с throttle = −1 и записанной speed > 0 / все строки со speed > 0. Оба значения берутся в момент записи.",
    "reverse_ratio": "Число строк со speed < 0 / samples.",
    "steering_left_ratio / steering_neutral_ratio / steering_right_ratio": "Число команд steering = −1, 0, +1 соответственно / samples.",
    "steering_changes_per_s": "Число смен steering между смежными строками сегмента / сумму Δt этих смежных интервалов в секундах. Границы сегментов исключены.",
    "collision_interval_ratio": "Число записей с collision = 1 / samples. Несколько соседних отметок могут относиться к одному контакту.",
    "mean_corner_abs_speed": "Сумма |speed| / corner_samples среди строк с абсолютной ненулевой curvature ≥ общего train P75. Один порог для всех групп.",
    "observed_span_s / last_timestamp_s": "Разность последнего и первого валидных timestamp и время от запуска до последней валидной записи соответственно.",
    "actual_hz": "Число смежных интервалов внутри сегментов / сумму их длительностей. Для всего dataset суммируются интервалы и секунды всех sessions.",
    "descriptive": "Для каждого поля — число строк, среднее, медиана, sample standard deviation (N−1), минимум, максимум и линейно интерполированные P5/P25/P75/P95.",
}


def table(records, columns):
    def display(value):
        if pd.isna(value):
            return "н/д"
        if isinstance(value, float):
            return f"{value:.5g}"
        return str(value).replace("|", "\\|").replace("\n", " ")
    return "\n".join(["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns),
                      *["| " + " | ".join(display(row[k]) for k in columns) + " |" for row in records]])


def write_report(directory, summary, players, tracks):
    overview, train = summary["overview"], summary["training"]
    quality = overview["quality"]
    source = summary["source"].upper()
    lines = [f"# PlayerClone AI · EDA · {source}", "", "## Покрытие и качество · все splits", "",
             f"Считано {quality['rows']} строк. Принято {quality['valid']}, исключено {quality['rejected']}. "
             f"В валидных строках число игроков — {overview['players']}, sessions — {overview['sessions']}, "
             f"трасс — {overview['tracks']}. Файлов на входе — {len(quality['files'])}.",
             f"Пропущенных значений — {overview['missing_values']}. "
             f"Причины исключений из quality report: {quality['reason_counts'] or 'не зарегистрированы'}.",
             f"Наблюдаемый span session — {overview['span_s_min']:.3f}–{overview['span_s_max']:.3f} s. "
             f"Последний timestamp — {overview['last_s_min']:.3f}–{overview['last_s_max']:.3f} s от запуска. "
             f"Фактическая частота внутри сегментов — {format_value(overview['actual_hz'])} Hz.",
             "", table(overview["splits"], ["split", "sessions", "observations", "aligned_pairs"]),
             "", table(overview["coverage"], ["player_id", "track_id", "sessions", "observations"]),
             "", "Session, которая проходит через несколько трасс, учитывается на каждой посещённой трассе.",
             "", "## Поведение · только train", "",
             f"В анализе {train['observations']} записанных состояний и команд. Для отдельной проверки "
             f"баланса supervised targets число пар равно {train['aligned_pairs']}. Режим alignment — "
             f"`{summary['telemetry_format']}`. В post_action target относится к следующей записи сегмента, "
             "в pre_action — к текущей. Источником поведения служат команды в момент их записи.",
             "", table([dict(field=k, **v) for k, v in train["descriptive"].items()],
                       ["field", "count", "mean", "median", "std", "min", "p5", "p25", "p75", "p95", "max"]),
             "", "Единицы измерения — px/s для скорости, px/s² для ускорения, px для sensors и 1/px для curvature. "
             "У дискретных команд основная интерпретация даётся по частотам классов.",
             "", "### Баланс классов", ""]
    for key in ("steering", "throttle"):
        counts = train["recorded_actions"][key]
        targets = train["aligned_targets"][key]
        lines.extend([f"**{key}**", "", table([{"class": v, "recorded": n, "recorded_pct": 100*n/train["observations"],
                                                "aligned_targets": targets[v], "target_pct": 100*targets[v]/train["aligned_pairs"]}
                                               for v, n in counts.items()],
                                              ["class", "recorded", "recorded_pct", "aligned_targets", "target_pct"]),
                      "", f"Размах долей target-классов {key} между наиболее и наименее частым — "
                      f"{100*(max(targets.values())-min(targets.values()))/train['aligned_pairs']:.1f} п.п.", ""])
    metrics = ["mean_abs_speed", "max_abs_speed", "acceleration_ratio", "braking_forward_ratio",
               "reverse_ratio", "steering_changes_per_s", "collision_interval_ratio", "corner_samples",
               "mean_corner_abs_speed"]
    lines += ["### Различия между игроками и трассами", ""]
    for frame, key in ((players, "player_id"), (tracks, "track_id")):
        lines.extend([table(frame.to_dict("records"), [key, "samples", *metrics]), ""])
    for frame, key, unit in ((players, "player_id", "игроков"), (tracks, "track_id", "трасс")):
        low = frame.loc[frame.mean_abs_speed.idxmin()]
        high = frame.loc[frame.mean_abs_speed.idxmax()]
        lines.append(f"Среди {unit} диапазон средней |speed| — от {low.mean_abs_speed:.2f} px/s "
                     f"({low[key]}) до {high.mean_abs_speed:.2f} px/s ({high[key]}).")
    for row in tracks.itertuples():
        lines.append(f"На {row.track_id} движение задним ходом занимает {row.reverse_ratio:.1%} строк. "
                     f"Признак collision отмечен в {row.collision_intervals} из {row.samples} интервалов "
                     f"({row.collision_interval_ratio:.2%}).")
    without_corners = tracks.loc[tracks.corner_samples.eq(0), "track_id"]
    if len(without_corners):
        lines.append("Под общий порог corner не попали строки на трассах " + ", ".join(without_corners)
                     + ". Средняя скорость в поворотах для них не определена.")
    lines += ["", f"Порог corner для этих train sessions — {train['corner_curvature_threshold']:.7g} 1/px. "
              "Число подходящих строк приведено рядом со средней скоростью в повороте.",
              "", "## Определения и ограничения", ""]
    lines += [f"- **{key}** — {description}" for key, description in DEFINITIONS.items()]
    lines += ["", "Доли взвешены по числу samples. При неравномерной записи они могут отличаться от долей времени. "
              "При нулевом знаменателе результат отсутствует. Корреляции Pearson рассчитываются только между "
              "observation полями. Дискретные команды рассматриваются как наблюдаемые действия и как targets.",
              "В post_action скорость уже отражает действие. Торможение до полной остановки может не попасть "
              "в долю торможения при положительной скорости. Без явного episode_id reset рядом со стартом "
              "может остаться незамеченным. Последний timestamp ограничивает наблюдаемую часть заезда.",
              "Геометрия трассы, длительность sessions и автокорреляция соседних строк ограничивают сравнение игроков. "
              "Наблюдения внутри session зависимы. Уровень доказательности нельзя оценивать по числу строк как по числу независимых заездов."]
    if summary["source"] == "synthetic":
        lines += ["Данные получены из scripted controller. Различия описывают генератор, "
                  "а выводы о поведении людей требуют human telemetry."]
    lines += ["", "## Графики", "", "Первые два графика показывают покрытие всех splits. Остальные построены по train. "
              "Time series и траектория показывают самый длинный непрерывный train-сегмент. При равенстве выбран первый по ID.", ""]
    lines += [f"- [{filename}]({filename})" for filename in summary["figures"]]
    (directory / "eda_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def format_value(value):
    return "н/д" if value is None else f"{value:.3f}"
