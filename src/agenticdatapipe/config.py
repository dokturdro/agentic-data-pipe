from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="BIKE_", env_file=".env", extra="ignore")

    feed_url: str = "https://gbfs.citibikenyc.com/gbfs/2.3/gbfs.json"
    system_id: str = "citibike-nyc"
    kafka_bootstrap_servers: str = "127.0.0.1:9092"
    kafka_topic: str = "bike.station_status.v1"
    kafka_group_id: str = "bike-pipeline-v1"
    prediction_audit_topic: str = "bike.prediction_audit.v1"
    prediction_audit_group_id: str = "bike-prediction-audit-v1"
    data_dir: Path = Path("data")
    batch_size: int = Field(default=5000, ge=1)
    batch_timeout_seconds: float = Field(default=30, gt=0)
    poll_seconds: float = Field(default=60, ge=60)
    metadata_refresh_seconds: float = Field(default=3600, ge=60)
    stale_seconds: int = Field(default=900, ge=1)
    repair_limit: int = Field(default=2, ge=0, le=2)
    http_timeout_seconds: float = Field(default=20, gt=0)
    openai_model: str = "gpt-6-luna"
    fixture_mode: bool = False
    storage_backend: Literal["local", "delta"] = "local"
    s3_endpoint: str = "http://localhost:8333"
    s3_bucket: str = "bike-lake"
    s3_region: str = "us-east-1"
    s3_access_key_id: str = "seaweedadmin"
    s3_secret_access_key: str = "seaweedadmin"
    s3_allow_http: bool = True
    observations_table: str = "delta/station_observations"
    prediction_audits_table: str = "delta/prediction_audits"
    raw_prefix: str = "raw/gbfs"
    audit_prefix: str = "audit/runs"
    dbt_project_dir: Path = Path("dbt")
    dbt_profiles_dir: Path = Path("dbt")
    dbt_path: Path = Path("data/dbt/bike.duckdb")
    dbt_target_path: Path = Path("data/dbt/target")
    dbt_log_path: Path = Path("data/dbt/logs")
    training_source: Literal["synthetic", "collected"] = "synthetic"
    synthetic_raw_history_path: Path = Path("data/training/synthetic_observations.parquet")
    feast_repo_path: Path = Path("feature_repo")
    feast_history_path: Path = Path("data/feast/station_features_history.parquet")
    feast_registry_path: Path = Path("data/feast/registry.db")
    feast_redis_connection: str = "localhost:6379"
    mlflow_tracking_uri: str = "http://localhost:5000"
    mlflow_experiment: str = "bike-availability-training"
    mlflow_monitoring_experiment: str = "bike-availability-monitoring"
    mlflow_model_name: str = "bike-availability-15m"
    mlflow_model_alias: str = "champion"
    feast_feature_service: str = "bike_availability_service"
    api_port: int = Field(default=8000, ge=1, le=65535)
    synthetic_history_days: int = Field(default=30, ge=7)
    synthetic_station_count: int = Field(default=8, ge=2)
    synthetic_seed: int = 42
    monitoring_window_hours: int = Field(default=24, ge=1)
    # below the 15-minute horizon, so a row can never match itself as its own label
    monitoring_label_tolerance_seconds: int = Field(default=120, ge=0, lt=900)
    monitoring_min_samples: int = Field(default=100, ge=1)
    monitoring_min_label_coverage: float = Field(default=0.9, ge=0, le=1)
    monitoring_psi_warning: float = Field(default=0.1, ge=0)
    monitoring_psi_failure: float = Field(default=0.25, ge=0)

    def s3_uri(self, key: str) -> str:
        return f"s3://{self.s3_bucket}/{key.lstrip('/')}"

    def delta_storage_options(self) -> dict[str, str] | None:
        if self.storage_backend == "local":
            return None
        return {
            "AWS_ACCESS_KEY_ID": self.s3_access_key_id,
            "AWS_SECRET_ACCESS_KEY": self.s3_secret_access_key,
            "AWS_REGION": self.s3_region,
            "AWS_ENDPOINT_URL": self.s3_endpoint,
            "AWS_VIRTUAL_HOSTED_STYLE_REQUEST": "false",
            "allow_http": str(self.s3_allow_http).lower(),
            "conditional_put": "etag",
        }
