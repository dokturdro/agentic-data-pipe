import json
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest

from agenticdatapipe import online
from agenticdatapipe.airflow_tasks import publish_batch_features
from agenticdatapipe.config import Settings
from agenticdatapipe.contracts import Batch
from agenticdatapipe.graph import build_graph
from agenticdatapipe.ingestion import snapshot_events
from agenticdatapipe.training import FEATURE_COLUMNS

NEW_YEAR = int(datetime(2026, 1, 1, tzinfo=UTC).timestamp())


def observation(station_id="one", last_reported=NEW_YEAR, bikes=5, docks=5, capacity=10):
    return {
        "station_id": station_id,
        "last_reported": last_reported,
        "source_updated_at": last_reported + 30,
        "num_bikes_available": bikes,
        "num_docks_available": docks,
        "capacity": capacity,
    }


def test_online_features_match_the_dbt_definitions():
    [row] = online.online_feature_rows(pd.DataFrame([observation()])).to_dict("records")
    assert row == {
        "station_id": "one",
        "event_timestamp": pd.Timestamp("2026-01-01 00:00:30", tz="UTC"),
        "feature_observed_at": NEW_YEAR,
        "hour_utc": 0,
        "day_of_week": 3,
        "available_bikes": 5,
        "available_docks": 5,
        "capacity": 10,
        "availability_ratio": 0.5,
    }
    assert set(FEATURE_COLUMNS) <= set(row)


def test_online_features_order_writes_by_feed_time():
    # the feed can correct a count without a new last_reported
    corrected = {**observation(bikes=4), "source_updated_at": NEW_YEAR + 90}
    rows = online.online_feature_rows(pd.DataFrame([corrected, observation()]))
    assert rows["available_bikes"].tolist() == [4]
    assert rows["feature_observed_at"].tolist() == [NEW_YEAR]
    assert rows["event_timestamp"].tolist() == [pd.Timestamp("2026-01-01 00:01:30", tz="UTC")]


def test_online_features_keep_the_latest_valid_report():
    rows = online.online_feature_rows(
        pd.DataFrame(
            [
                observation(last_reported=NEW_YEAR + 60, bikes=4),
                observation(bikes=5),
                observation("overfull", bikes=11, docks=0),
            ]
        )
    )
    assert rows["station_id"].tolist() == ["one"]
    assert rows["available_bikes"].tolist() == [4]


@pytest.fixture
def persisted(tmp_path):
    settings = Settings(data_dir=tmp_path, feast_registry_path=tmp_path / "registry.db")
    records = snapshot_events(
        json.loads(Path("fixtures/stations_variation.json").read_text(encoding="utf-8"))
    )
    batch = Batch(batch_id="live", records=records)
    build_graph(settings, fixture=True).invoke({"batch": batch.model_dump()})
    return settings


def test_publishing_waits_for_the_first_training_run(monkeypatch, persisted):
    store = Mock()
    monkeypatch.setattr(online, "FeatureStore", store)
    assert online.publish_online_features(persisted, "live")["status"] == "skipped"
    store.assert_not_called()


def test_persisted_batch_is_published(monkeypatch, persisted):
    persisted.feast_registry_path.touch()
    monkeypatch.setattr(online, "configure_feast_environment", Mock())
    store = Mock()
    monkeypatch.setattr(online, "FeatureStore", Mock(return_value=store))
    result = online.publish_online_features(persisted, "live")
    assert result == {"status": "published", "stations": 2}
    [call] = store.write_to_online_store.call_args_list
    assert call.args == ("station_features",)
    assert set(call.kwargs["df"]["station_id"]) == {"demo-1", "demo-2"}


def test_empty_batch_is_not_published():
    assert publish_batch_features({"status": "empty"}) == {"status": "empty"}
