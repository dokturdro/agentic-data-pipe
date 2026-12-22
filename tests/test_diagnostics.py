import mlflow
import numpy as np
import pandas as pd
import pytest
from mlflow import MlflowClient
from sklearn.base import BaseEstimator, RegressorMixin

from agenticdatapipe.diagnostics import (
    error_breakdown,
    feature_importance,
    log_model_diagnostics,
)

FEATURES = ["hour_utc", "available_bikes"]


class AddsOneBike(RegressorMixin, BaseEstimator):
    def fit(self, features, target):
        return self

    def predict(self, features):
        return features["available_bikes"].to_numpy() + 1.0


@pytest.fixture
def test_rows():
    return pd.DataFrame(
        {
            "station_id": ["one", "two"] * 24,
            "hour_utc": np.repeat(np.arange(24), 2),
            "available_bikes": np.arange(48) % 13,
        }
    )


def test_error_breakdown_compares_with_the_persistence_baseline(test_rows):
    # station "one" gains the predicted bike, station "two" does not change
    target = test_rows["available_bikes"] + (test_rows["station_id"] == "one")
    prediction = AddsOneBike().predict(test_rows)
    breakdown = error_breakdown(test_rows, target, prediction, "station_id")
    assert breakdown.to_dict("records") == [
        {"station_id": "one", "model_mae": 0.0, "baseline_mae": 1.0, "samples": 24},
        {"station_id": "two", "model_mae": 1.0, "baseline_mae": 0.0, "samples": 24},
    ]


def test_feature_importance_ranks_the_used_feature_first(test_rows):
    target = test_rows["available_bikes"] + 1
    importance = feature_importance(AddsOneBike(), test_rows[FEATURES], target)
    assert list(importance["feature"]) == ["available_bikes", "hour_utc"]
    assert importance.loc[0, "mae_increase"] > 0
    assert importance.loc[1, "mae_increase"] == 0


def test_diagnostics_are_logged_to_the_active_run(tmp_path, test_rows):
    previous_uri = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    try:
        experiment = mlflow.create_experiment("test", (tmp_path / "artifacts").as_uri())
        with mlflow.start_run(experiment_id=experiment) as run:
            log_model_diagnostics(
                AddsOneBike(), test_rows, test_rows[FEATURES], test_rows["available_bikes"] + 1
            )
        logged = {item.path for item in MlflowClient().list_artifacts(run.info.run_id, "diagnostics")}
    finally:
        mlflow.set_tracking_uri(previous_uri)
    charts = {"feature_importance", "error_by_hour", "error_by_station"}
    assert logged == (
        {f"diagnostics/{name}.{kind}" for name in charts for kind in ("png", "json")}
        | {"diagnostics/predicted_vs_actual_change.png"}
    )
