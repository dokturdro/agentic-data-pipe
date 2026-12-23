from __future__ import annotations

from typing import Any

import pandas as pd
from feast import FeatureStore

from agenticdatapipe.config import Settings
from agenticdatapipe.training import configure_feast_environment

FEATURE_VIEW = "station_features"


def online_feature_rows(observations: pd.DataFrame) -> pd.DataFrame:
    """Build the latest feature row per station.

    Mirrors the dbt feature models, including the bounds applied to collected history.
    """
    bikes = observations["num_bikes_available"]
    docks = observations["num_docks_available"]
    capacity = observations["capacity"]
    latest = (
        observations[bikes.between(0, capacity) & docks.between(0, capacity)]
        .sort_values(["last_reported", "source_updated_at"])
        .drop_duplicates("station_id", keep="last")
    )
    observed_at = pd.to_datetime(latest["last_reported"], unit="s", utc=True)
    return pd.DataFrame(
        {
            "station_id": latest["station_id"].astype(str),
            # counts can change while last_reported stays the same, and Redis ignores rows that
            # are not newer, so order writes by the feed time instead
            "event_timestamp": pd.to_datetime(latest["source_updated_at"], unit="s", utc=True),
            "feature_observed_at": latest["last_reported"].astype("int64"),
            "hour_utc": observed_at.dt.hour.astype("int64"),
            "day_of_week": observed_at.dt.dayofweek.astype("int64"),
            "available_bikes": latest["num_bikes_available"].astype("int64"),
            "available_docks": latest["num_docks_available"].astype("int64"),
            "capacity": latest["capacity"].astype("int64"),
            "availability_ratio": latest["num_bikes_available"] / latest["capacity"],
        }
    ).reset_index(drop=True)


def publish_online_features(settings: Settings, batch_id: str) -> dict[str, Any]:
    """Write a persisted batch to the online store; Redis keeps rows that are already newer."""
    if not settings.feast_registry_path.exists():
        # the training DAG creates the registry, and there is no model to serve before it runs
        return {"status": "skipped", "reason": "features are not registered yet"}
    observations = pd.read_parquet(
        settings.data_dir / "batches" / batch_id / "observations.parquet"
    )
    rows = online_feature_rows(observations)
    if rows.empty:
        return {"status": "empty"}
    configure_feast_environment(settings)
    store = FeatureStore(repo_path=str(settings.feast_repo_path))
    store.write_to_online_store(FEATURE_VIEW, df=rows)
    return {"status": "published", "stations": len(rows)}
