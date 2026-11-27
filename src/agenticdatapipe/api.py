from __future__ import annotations

import logging
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

import pandas as pd
from fastapi import FastAPI, HTTPException
from feast import FeatureStore
from pydantic import BaseModel, Field

from agenticdatapipe.audit import PredictionAuditPublisher
from agenticdatapipe.config import Settings
from agenticdatapipe.contracts import PredictionAudit
from agenticdatapipe.training import (
    FEATURE_COLUMNS,
    configure_feast_environment,
    load_aliased_model,
)

logger = logging.getLogger(__name__)


class PredictionRequest(BaseModel):
    station_id: str = Field(min_length=1)


class PredictionResponse(BaseModel):
    request_id: str
    station_id: str
    predicted_available_bikes_15m: int
    raw_prediction: float
    current_available_bikes: int
    capacity: int
    horizon_minutes: int = 15
    model_name: str
    model_version: str
    model_alias: str
    feature_observed_at: datetime
    served_at: datetime


class HealthResponse(BaseModel):
    status: str
    model_name: str
    model_version: str
    model_alias: str
    audit_status: str
    audit_failed_events: int


@dataclass(frozen=True)
class PredictionResult:
    response: PredictionResponse
    audit: PredictionAudit


class StationFeaturesNotFound(LookupError):
    pass


class PredictionRuntime:
    def __init__(
        self,
        settings: Settings,
        feature_store: FeatureStore,
        feature_service: Any,
        model: Any,
        model_version: str,
    ) -> None:
        self.settings = settings
        self.feature_store = feature_store
        self.feature_service = feature_service
        self.model = model
        self.model_version = model_version

    @classmethod
    def load(cls, settings: Settings) -> PredictionRuntime:
        configure_feast_environment(settings)
        model, version = load_aliased_model(settings)
        store = FeatureStore(repo_path=str(settings.feast_repo_path))
        service = store.get_feature_service(settings.feast_feature_service)
        return cls(settings, store, service, model, str(version.version))

    def predict(self, station_id: str) -> PredictionResult:
        values = self.feature_store.get_online_features(
            features=self.feature_service,
            entity_rows=[{"station_id": station_id}],
        ).to_dict()
        required = [*FEATURE_COLUMNS, "feature_observed_at"]
        if any(not values.get(name) or values[name][0] is None for name in required):
            raise StationFeaturesNotFound(
                f"No complete online feature row for station {station_id!r}"
            )

        features = {name: values[name][0] for name in FEATURE_COLUMNS}
        model_input = pd.DataFrame([features], columns=FEATURE_COLUMNS)
        raw_prediction = float(self.model.predict(model_input)[0])
        capacity = int(features["capacity"])
        bounded_prediction = max(0, min(capacity, round(raw_prediction)))
        served_at = datetime.now(UTC)
        feature_observed_at = datetime.fromtimestamp(int(values["feature_observed_at"][0]), UTC)
        request_id = uuid4().hex
        response = PredictionResponse(
            request_id=request_id,
            station_id=station_id,
            predicted_available_bikes_15m=bounded_prediction,
            raw_prediction=raw_prediction,
            current_available_bikes=int(features["available_bikes"]),
            capacity=capacity,
            model_name=self.settings.mlflow_model_name,
            model_version=self.model_version,
            model_alias=self.settings.mlflow_model_alias,
            feature_observed_at=feature_observed_at,
            served_at=served_at,
        )
        audit = PredictionAudit(
            event_id=request_id,
            request_id=request_id,
            station_id=station_id,
            served_at=served_at,
            feature_observed_at=feature_observed_at,
            target_at=feature_observed_at + timedelta(minutes=15),
            model_name=self.settings.mlflow_model_name,
            model_version=self.model_version,
            model_alias=self.settings.mlflow_model_alias,
            raw_prediction=raw_prediction,
            predicted_available_bikes_15m=bounded_prediction,
            **features,
        )
        return PredictionResult(response=response, audit=audit)


def create_app(
    settings: Settings | None = None,
    runtime_factory: Callable[[Settings], PredictionRuntime] = PredictionRuntime.load,
    audit_publisher_factory: Callable[
        [Settings], PredictionAuditPublisher
    ] = PredictionAuditPublisher,
) -> FastAPI:
    app_settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        try:
            application.state.runtime = runtime_factory(app_settings)
            application.state.startup_error = None
        except Exception as exc:  # noqa: BLE001
            application.state.runtime = None
            application.state.startup_error = f"{type(exc).__name__}: {exc}"
        try:
            application.state.audit_publisher = audit_publisher_factory(app_settings)
        except Exception:
            logger.exception("Prediction audit publisher is unavailable")
            application.state.audit_publisher = None
        try:
            yield
        finally:
            publisher = application.state.audit_publisher
            if publisher is not None:
                publisher.close()

    application = FastAPI(
        title="Bike availability prediction API",
        version="0.1.0",
        lifespan=lifespan,
    )

    def ready_runtime() -> PredictionRuntime:
        runtime = application.state.runtime
        if runtime is None:
            raise HTTPException(
                status_code=503,
                detail=f"Serving dependencies are unavailable: {application.state.startup_error}",
            )
        return runtime

    @application.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        runtime = ready_runtime()
        publisher = application.state.audit_publisher
        audit_status = (
            "unavailable"
            if publisher is None
            else "degraded"
            if publisher.failed_events
            else "ready"
        )
        return HealthResponse(
            status="ready",
            model_name=runtime.settings.mlflow_model_name,
            model_version=runtime.model_version,
            model_alias=runtime.settings.mlflow_model_alias,
            audit_status=audit_status,
            audit_failed_events=publisher.failed_events if publisher is not None else 0,
        )

    @application.post("/predict", response_model=PredictionResponse)
    def predict(request: PredictionRequest) -> PredictionResponse:
        runtime = ready_runtime()
        try:
            result = runtime.predict(request.station_id)
        except StationFeaturesNotFound as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=503, detail=f"Prediction dependencies are unavailable: {exc}"
            ) from exc

        publisher = application.state.audit_publisher
        if publisher is not None:
            # audits are best-effort; failures are counted by the publisher and shown in /health
            try:
                publisher.publish(result.audit)
            except Exception:
                logger.exception("Failed to publish prediction audit %s", result.audit.event_id)
        return result.response

    return application


app = create_app()
