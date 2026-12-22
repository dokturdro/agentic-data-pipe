from __future__ import annotations

from typing import Any

import mlflow
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from sklearn.inspection import permutation_importance

MODEL_COLOR = "#257de0"
BASELINE_COLOR = "#f47230"
TEXT_COLOR = "#191919"
MUTED_TEXT_COLOR = "#666666"
AXIS_COLOR = "#c2c2c2"
GRID_COLOR = "#e7e7e7"
MAX_CHARTED_STATIONS = 20


def feature_importance(model: Any, features: pd.DataFrame, target: pd.Series) -> pd.DataFrame:
    """Measure how much the MAE grows, in bikes, when each feature is shuffled."""
    result = permutation_importance(
        model,
        features,
        target,
        scoring="neg_mean_absolute_error",
        n_repeats=5,
        max_samples=min(len(features), 10_000),
        random_state=0,
    )
    return pd.DataFrame(
        {"feature": features.columns, "mae_increase": result.importances_mean}
    ).sort_values("mae_increase", ascending=False, ignore_index=True)


def error_breakdown(
    test: pd.DataFrame, target: pd.Series, prediction: np.ndarray, group_by: str
) -> pd.DataFrame:
    """Compare the model with the persistence baseline within each group."""
    errors = pd.DataFrame(
        {
            group_by: test[group_by],
            "model_mae": (target - prediction).abs(),
            "baseline_mae": (target - test["available_bikes"]).abs(),
        }
    )
    groups = errors.groupby(group_by)
    return groups.mean().assign(samples=groups.size()).reset_index()


def _chart(title: str, height: float = 4.5) -> tuple[Figure, Axes]:
    figure = Figure(figsize=(8, height), dpi=150, layout="constrained", facecolor="white")
    axes = figure.subplots()
    axes.set_title(title, loc="left", color=TEXT_COLOR, fontsize=12, pad=28)
    axes.spines[["top", "right"]].set_visible(False)
    axes.spines[["left", "bottom"]].set_color(AXIS_COLOR)
    axes.tick_params(colors=MUTED_TEXT_COLOR, length=0)
    axes.xaxis.label.set_color(MUTED_TEXT_COLOR)
    axes.yaxis.label.set_color(MUTED_TEXT_COLOR)
    axes.set_axisbelow(True)
    return figure, axes


def _legend_above(axes: Axes) -> None:
    axes.legend(
        loc="lower left",
        bbox_to_anchor=(0, 1),
        ncols=3,
        frameon=False,
        labelcolor=MUTED_TEXT_COLOR,
        borderaxespad=0.2,
    )


def importance_chart(importance: pd.DataFrame) -> Figure:
    figure, axes = _chart("What the model relies on")
    bars = axes.barh(
        importance["feature"], importance["mae_increase"], height=0.5, color=MODEL_COLOR
    )
    axes.bar_label(bars, fmt="%.2f", padding=4, color=TEXT_COLOR)
    axes.invert_yaxis()
    axes.set_xlabel("Increase in error when the feature is shuffled (bikes)")
    axes.grid(axis="x", color=GRID_COLOR, linewidth=0.8)
    return figure


def hourly_error_chart(by_hour: pd.DataFrame) -> Figure:
    figure, axes = _chart("Error by hour of day")
    for column, color, label in (
        ("model_mae", MODEL_COLOR, "Model"),
        ("baseline_mae", BASELINE_COLOR, "Baseline: no change"),
    ):
        axes.plot(by_hour["hour_utc"], by_hour[column], color=color, linewidth=2, label=label)
    axes.set_ylim(bottom=0)
    axes.set_xticks(range(0, 24, 3))
    axes.set_xlabel("Hour (UTC)")
    axes.set_ylabel("Mean absolute error (bikes)")
    axes.grid(axis="y", color=GRID_COLOR, linewidth=0.8)
    _legend_above(axes)
    return figure


def station_error_chart(by_station: pd.DataFrame) -> Figure:
    worst = by_station.nlargest(MAX_CHARTED_STATIONS, "model_mae")
    title = "Error by station"
    if len(worst) < len(by_station):
        title = f"Error by station: {len(worst)} highest of {len(by_station)}"
    figure, axes = _chart(title, height=1.8 + 0.45 * len(worst))
    positions = np.arange(len(worst))
    axes.barh(positions - 0.18, worst["model_mae"], height=0.32, color=MODEL_COLOR, label="Model")
    axes.barh(
        positions + 0.18,
        worst["baseline_mae"],
        height=0.32,
        color=BASELINE_COLOR,
        label="Baseline: no change",
    )
    axes.set_yticks(positions, worst["station_id"])
    axes.invert_yaxis()
    axes.set_xlabel("Mean absolute error (bikes)")
    axes.grid(axis="x", color=GRID_COLOR, linewidth=0.8)
    _legend_above(axes)
    return figure


def predicted_change_chart(
    test: pd.DataFrame, target: pd.Series, prediction: np.ndarray
) -> Figure:
    """Plot changes, because raw counts barely move and flatter any model."""
    changes = pd.DataFrame(
        {
            "actual": target - test["available_bikes"],
            "predicted": prediction - test["available_bikes"],
        }
    )
    quartiles = changes.groupby("actual")["predicted"].quantile([0.25, 0.5, 0.75]).unstack()
    limits = [changes["actual"].min(), changes["actual"].max()]
    figure, axes = _chart("Predicted and actual change over 15 minutes")
    axes.plot(limits, limits, color=MUTED_TEXT_COLOR, linewidth=1, label="Perfect prediction")
    axes.axhline(0, color=BASELINE_COLOR, linewidth=2, label="Baseline: no change")
    axes.errorbar(
        quartiles.index,
        quartiles[0.5],
        yerr=[quartiles[0.5] - quartiles[0.25], quartiles[0.75] - quartiles[0.5]],
        fmt="o",
        markersize=8,
        color=MODEL_COLOR,
        linewidth=2,
        label="Model: median and middle half",
    )
    axes.set_xlabel("Actual change (bikes)")
    axes.set_ylabel("Predicted change (bikes)")
    axes.grid(color=GRID_COLOR, linewidth=0.8)
    _legend_above(axes)
    return figure


def log_model_diagnostics(
    model: Any, test: pd.DataFrame, features: pd.DataFrame, target: pd.Series
) -> None:
    """Log diagnostic charts and their underlying tables to the active MLflow run."""
    prediction = model.predict(features)
    importance = feature_importance(model, features, target)
    by_hour = error_breakdown(test, target, prediction, "hour_utc")
    by_station = error_breakdown(test, target, prediction, "station_id")
    for name, table in (
        ("feature_importance", importance),
        ("error_by_hour", by_hour),
        ("error_by_station", by_station),
    ):
        mlflow.log_table(table, f"diagnostics/{name}.json")
    for name, figure in (
        ("feature_importance", importance_chart(importance)),
        ("error_by_hour", hourly_error_chart(by_hour)),
        ("error_by_station", station_error_chart(by_station)),
        ("predicted_vs_actual_change", predicted_change_chart(test, target, prediction)),
    ):
        mlflow.log_figure(figure, f"diagnostics/{name}.png")
