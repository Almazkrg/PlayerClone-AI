"""Headless PNG figures. Only the first two panels receive coverage from held-out sessions."""
from contextlib import contextmanager

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import seaborn as sns

from ml.preprocessing.schema import OBSERVATIONS

BLUE = "#285d80"
TEAL = "#087e75"
ORANGE = "#bd5a28"
INK = "#1d3343"


def render(directory, source, coverage, train, players):
    files = []

    @contextmanager
    def panel(name, title, scope="train", size=(9, 5), nrows=1):
        fig, axes = plt.subplots(nrows=nrows, figsize=size, layout="constrained", squeeze=False)
        try:
            fig.suptitle(f"{source.upper()}  /  {scope.upper()}\n{title}", ha="left",
                         x=0.025, fontsize=15, color=INK, fontweight="bold")
            yield axes[:, 0]
            fig.savefig(directory / f"{name}.png", dpi=145, facecolor="white",
                        metadata={"Title": f"{source.upper()} / {scope} / {title}"})
            files.append(f"{name}.png")
        finally:
            plt.close(fig)

    def bars(ax, series, xlabel, percent=False, color=BLUE):
        y = np.arange(len(series))
        ax.barh(y, series.fillna(0), color=color, height=0.62)
        ax.set_yticks(y, labels=list(map(str, series.index)))
        ax.invert_yaxis()
        ax.set_xlabel(xlabel)
        for i, v in enumerate(series):
            label = "н/д" if not np.isfinite(v) else (f"{v:.1%}" if percent else f"{v:,.2f}".rstrip("0").rstrip("."))
            ax.annotate(label, (0 if not np.isfinite(v) else v, i), xytext=(5, 0),
                        textcoords="offset points", va="center", fontsize=9)
        ax.set_xlim(0, max(series.dropna().max() * 1.22 if series.notna().any() else 0, 0.01))
        if percent:
            ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y", visible=False)

    with sns.axes_style("whitegrid"), plt.rc_context({"font.size": 10, "axes.spines.top": False,
                                                       "axes.spines.right": False}):
        for name, title, group, unit in (
            ("01_player_coverage", "Объём записи по игрокам", coverage.groupby("player_id").size(), "Валидные строки"),
            ("02_track_sessions", "Покрытие трасс", coverage.groupby("track_id").session_id.nunique(), "Уникальные sessions"),
        ):
            with panel(name, title, "все splits", size=(9, max(4, 2 + 0.4 * len(group)))) as (ax,):
                bars(ax, group, unit)
        with panel("03_speed", "Распределение модуля скорости") as (ax,):
            ax.hist(train.absolute_speed, bins=40, color=TEAL, edgecolor="white")
            ax.set(xlabel="Модуль скорости, px/s", ylabel="Строки")
        with panel("04_acceleration", "Распределение signed acceleration") as (ax,):
            values, counts = np.unique(train.acceleration, return_counts=True)
            ax.step(values, np.cumsum(counts) / counts.sum(), where="post", color=BLUE, lw=2)
            ax.scatter(values, np.cumsum(counts) / counts.sum(), s=12, color=BLUE)
            ax.set_xscale("symlog", linthresh=250)
            ax.set(xlabel="Ускорение, px/s² (symlog)", ylabel="Накопленная доля строк")
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        for key, name, labels in (("steering", "05_steering", ("Влево", "Прямо", "Вправо")),
                                  ("throttle", "06_throttle", ("Тормоз / reverse", "Нейтраль", "Газ"))):
            with panel(name, f"Команды {key} в момент записи") as (ax,):
                series = train[key].value_counts(normalize=True).reindex([-1, 0, 1], fill_value=0)
                series.index = [f"{v:+d}   {label}" for v, label in zip((-1, 0, 1), labels)]
                bars(ax, series, "Доля записанных команд", percent=True)
        for key, name, title, unit, percent in (
            ("mean_abs_speed", "07_player_speed", "Средний модуль скорости по игрокам", "px/s", False),
            ("braking_forward_ratio", "08_player_braking", "Торможение при движении вперёд", "Доля строк с положительной скоростью", True),
            ("collision_interval_ratio", "09_player_collisions", "Интервалы с отметкой collision", "Доля всех строк игрока", True),
        ):
            with panel(name, title, size=(9, max(4, 2 + 0.4 * len(players)))) as (ax,):
                bars(ax, players.set_index("player_id")[key].astype(float), unit, percent, color=TEAL)
        with panel("10_correlation", "Pearson correlation между observation полями", size=(10, 8)) as (ax,):
            corr = train[list(OBSERVATIONS)].corr()
            sns.heatmap(corr, vmin=-1, vmax=1, cmap="vlag", annot=True, fmt=".2f",
                        square=True, ax=ax, cbar_kws={"label": "Pearson r", "shrink": 0.75})
            ax.tick_params(axis="x", labelrotation=40)
            for label in ax.get_xticklabels():
                label.set_ha("right")
        with panel("11_speed_curvature", "Скорость и локальная кривизна по трассам") as (ax,):
            sns.scatterplot(data=train, x="track_curvature", y="absolute_speed", hue="track_id",
                            palette="colorblind", alpha=0.35, linewidth=0, s=15, ax=ax)
            ax.set(xlabel="Curvature, 1/px", ylabel="Модуль скорости, px/s")
            ax.legend(title="Трасса")

        # Longest uninterrupted train segment; deterministic tie break on IDs.
        segment_keys = ["session_id", "segment_id"]
        example_key = train.groupby(segment_keys).size().idxmax()
        example = train.groupby(segment_keys).get_group(example_key)
        sid = str(example_key[0])
        caption = f"{example.player_id.iloc[0]} · {example.track_id.iloc[0]} · session {sid[:8]}"
        with panel("12_speed_actions", f"Скорость и записанные команды · {caption}", size=(11, 7), nrows=3) as axes:
            for ax, key, unit, color in zip(axes, ("speed", "steering", "throttle"),
                                            ("Скорость, px/s", "Steering", "Throttle"), (BLUE, TEAL, ORANGE)):
                ax.plot(example.timestamp, example[key], color=color, lw=1.25,
                        drawstyle="default" if key == "speed" else "steps-post")
                ax.set_ylabel(unit)
                if key != "speed":
                    ax.set_yticks([-1, 0, 1])
            axes[-1].set_xlabel("Время от начала session, s")
        with panel("13_trajectory", f"Траектория игрока · {caption}", size=(9, 7)) as (ax,):
            ax.plot(example.position_x, example.position_y, color=BLUE, lw=1.5)
            for i, marker, label, color in ((0, "o", "Начало", TEAL), (-1, "X", "Конец", ORANGE)):
                point = example.iloc[i]
                ax.scatter(point.position_x, point.position_y, marker=marker, s=65, label=label, color=color)
            ax.set(xlabel="position_x, px", ylabel="position_y, px", aspect="equal")
            ax.invert_yaxis()
            ax.legend()
    return files
