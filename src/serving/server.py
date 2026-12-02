"""Phase 5: Fault-tolerant ETA inference service using LitServe + FastAPI and 4-layer defense."""

from __future__ import annotations

import argparse
import asyncio
import ctypes
import logging
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable

import litserve as ls
import mlflow
import mlflow.lightgbm
import numpy as np
import pandas as pd
import polars as pl
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field, ValidationError

from src.config import load_data_contract, load_model_config, resolve_project_path
from src.serving.fallback import cpu_rule_fallback

logger = logging.getLogger(__name__)


class TripRequest(BaseModel):
    """Validated input schema for a single NYC TLC taxi ETA request."""

    trip_distance: float = Field(..., gt=0.0, le=150.0)
    passenger_count: float = Field(default=1.0, ge=1.0, le=8.0)
    PULocationID: int = Field(..., ge=1, le=265)
    DOLocationID: int = Field(..., ge=1, le=265)
    tpep_pickup_datetime: datetime | None = None
    RatecodeID: int = Field(default=1, ge=1, le=99)
    VendorID: int = Field(default=1, ge=1, le=99)


class BatchPredictRequest(BaseModel):
    """Wrapper schema for batch prediction requests."""

    trips: list[TripRequest] = Field(..., min_length=1)


class TripPrediction(BaseModel):
    """Prediction response schema including SLA latency and degradation telemetry."""

    predicted_duration_min: float
    model_version: str
    latency_ms: float
    is_degraded: bool
    circuit_state: str = "closed"


class BatchPredictResponse(BaseModel):
    """Response schema for wrapped batch prediction requests."""

    predictions: list[TripPrediction]
    batch_size: int
    total_latency_ms: float


class CircuitState(str, Enum):
    """Circuit breaker finite states."""

    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitOpenError(RuntimeError):
    """Raised immediately when the circuit breaker is open."""


@dataclass
class CircuitBreaker:
    """Thread-safe consecutive-failure circuit breaker."""

    failure_threshold: int = 3
    recovery_seconds: float = 30.0

    def __post_init__(self) -> None:
        self._lock = threading.Lock()
        self._failure_count = 0
        self._state = CircuitState.CLOSED
        self._opened_at: float | None = None

    @property
    def state(self) -> CircuitState:
        with self._lock:
            if (
                self._state == CircuitState.OPEN
                and self._opened_at is not None
                and (time.monotonic() - self._opened_at) >= self.recovery_seconds
            ):
                self._state = CircuitState.HALF_OPEN
            return self._state

    def allow_request(self) -> bool:
        return self.state != CircuitState.OPEN

    def record_success(self) -> None:
        with self._lock:
            self._failure_count = 0
            self._state = CircuitState.CLOSED
            self._opened_at = None

    def record_failure(self) -> None:
        with self._lock:
            self._failure_count += 1
            if self._failure_count >= self.failure_threshold:
                if self._state != CircuitState.OPEN:
                    logger.error(
                        "Circuit breaker OPENED after %d consecutive failures (recovery=%ss)",
                        self._failure_count,
                        self.recovery_seconds,
                    )
                self._state = CircuitState.OPEN
                self._opened_at = time.monotonic()


class SpeedLookupStore:
    """In-memory historical route/zone speed lookups built from leak-free training history."""

    def __init__(
        self,
        route_speeds: dict[tuple[int, int], float] | None = None,
        pu_hour_speeds: dict[tuple[int, int], float] | None = None,
        pu_speeds: dict[int, float] | None = None,
        do_speeds: dict[int, float] | None = None,
        global_speed_mph: float = 14.0,
    ) -> None:
        self.route_speeds = route_speeds or {}
        self.pu_hour_speeds = pu_hour_speeds or {}
        self.pu_speeds = pu_speeds or {}
        self.do_speeds = do_speeds or {}
        self.global_speed_mph = float(global_speed_mph)

    @classmethod
    def from_parquet(cls, lookup_path: Any, global_speed_mph: float = 14.0) -> "SpeedLookupStore":
        """Load precomputed leak-free speed lookup table via Polars."""
        if not lookup_path.exists():
            return cls(global_speed_mph=global_speed_mph)
        df = pl.read_parquet(lookup_path)
        route_speeds: dict[tuple[int, int], float] = {}
        pu_hour_speeds: dict[tuple[int, int], float] = {}
        pu_speeds: dict[int, float] = {}
        do_speeds: dict[int, float] = {}

        for row in df.iter_rows(named=True):
            level = row["level"]
            spd = float(row["speed_mph"])
            if level == "route":
                route_speeds[(int(row["PULocationID"]), int(row["DOLocationID"]))] = spd
            elif level == "pu_hour":
                pu_hour_speeds[(int(row["PULocationID"]), int(row["pickup_hour"]))] = spd
            elif level == "pu":
                pu_speeds[int(row["PULocationID"])] = spd
            elif level == "do":
                do_speeds[int(row["DOLocationID"])] = spd

        return cls(
            route_speeds=route_speeds,
            pu_hour_speeds=pu_hour_speeds,
            pu_speeds=pu_speeds,
            do_speeds=do_speeds,
            global_speed_mph=global_speed_mph,
        )


def load_champion_model(model_cfg: dict[str, Any] | None = None) -> tuple[Any, str]:
    """Load `@champion` (or latest registered version) from MLflow 3 Model Registry."""
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    cfg = model_cfg or load_model_config()
    env_uri = os.environ.get("MLFLOW_TRACKING_URI")
    if env_uri:
        mlflow.set_tracking_uri(env_uri)
    else:
        db_path = resolve_project_path("mlflow.db")
        mlflow.set_tracking_uri(f"sqlite:///{db_path.as_posix()}")

    reg_name = cfg["mlflow"]["registered_model_name"]
    champ_alias = cfg["mlflow"]["champion_alias"]
    client = mlflow.tracking.MlflowClient()

    try:
        mv = client.get_model_version_by_alias(reg_name, champ_alias)
        model = mlflow.lightgbm.load_model(f"models:/{reg_name}@{champ_alias}")
        return model, f"{reg_name}@champion(v{mv.version})"
    except Exception:
        versions = client.search_model_versions(f"name='{reg_name}'")
        if not versions:
            raise RuntimeError(f"No model versions available in MLflow registry for '{reg_name}'.")
        latest = max(versions, key=lambda v: int(v.version))
        model = mlflow.lightgbm.load_model(f"models:/{reg_name}/{latest.version}")
        return model, f"{reg_name}:v{latest.version}"


class FaultTolerantPredictor:
    """4-layer defense wrapper: Fallback -> Circuit Breaker -> Retry -> Timeout(80ms)."""

    def __init__(
        self,
        model: Any | None = None,
        model_version: str = "uninitialized",
        speed_store: SpeedLookupStore | None = None,
        model_cfg: dict[str, Any] | None = None,
        infer_fn: Callable[[pd.DataFrame], np.ndarray] | None = None,
    ) -> None:
        self.cfg = model_cfg or load_model_config()
        serving_cfg = self.cfg["serving"]
        feat_cfg = self.cfg["features"]

        self.feature_columns: list[str] = list(feat_cfg["feature_columns"])
        self.categorical_columns: list[str] = list(feat_cfg["categorical_columns"])
        self.airport_ids: set[int] = {int(x) for x in feat_cfg["airport_location_ids"]}

        self.timeout_ms: float = float(serving_cfg["timeout_ms"])
        self.retry_attempts: int = int(serving_cfg["retry_attempts"])
        self.retry_delay_ms: float = float(serving_cfg["retry_delay_ms"])
        self.fallback_default_speed_mph: float = float(serving_cfg["fallback_default_speed_mph"])

        self.circuit_breaker = CircuitBreaker(
            failure_threshold=int(serving_cfg["circuit_breaker_failure_threshold"]),
            recovery_seconds=float(serving_cfg["circuit_breaker_recovery_seconds"]),
        )
        # On Windows, request 1ms OS timer resolution so 80ms timeout SLA does not overshoot by 15.6ms ticks
        if sys.platform == "win32":
            try:
                ctypes.WinDLL("winmm").timeBeginPeriod(1)
            except Exception:
                pass
        # Persistent executor so timed-out threads never block __exit__(wait=True)
        self._executor = ThreadPoolExecutor(max_workers=8, thread_name_prefix="ml-infer")
        # Pre-warm worker threads so first inferences do not pay thread-creation latency
        for _ in self._executor.map(lambda _: None, range(8)):
            pass

        if speed_store is not None:
            self.speed_store = speed_store
        else:
            d_cfg = load_data_contract()
            lookup_path = resolve_project_path(d_cfg["paths"]["curated_dir"]) / "speed_lookup.parquet"
            self.speed_store = SpeedLookupStore.from_parquet(
                lookup_path, global_speed_mph=float(feat_cfg["global_prior_speed_mph"])
            )

        self.model = model
        self.model_version = model_version
        self._custom_infer_fn = infer_fn

    def load_from_registry(self) -> None:
        """Load the MLflow champion model if not already loaded."""
        if self.model is None and self._custom_infer_fn is None:
            self.model, self.model_version = load_champion_model(self.cfg)
            logger.info("Loaded inference model: %s", self.model_version)

    def build_feature_frame(self, trips: list[TripRequest]) -> pd.DataFrame:
        """Transform validated TripRequest objects into exact training feature columns (<0.5ms)."""
        n = len(trips)
        store = self.speed_store
        cat_set = set(self.categorical_columns)
        cols: dict[str, np.ndarray] = {
            c: np.empty(n, dtype=np.int32 if c in cat_set else np.float64)
            for c in self.feature_columns
        }

        now_dt = datetime.now(timezone.utc)
        for i, req in enumerate(trips):
            dt = req.tpep_pickup_datetime or now_dt
            pickup_hour = dt.hour
            pickup_dayofweek = dt.weekday()
            is_weekend = 1 if pickup_dayofweek >= 5 else 0
            is_rush = 1 if (pickup_dayofweek < 5 and (7 <= pickup_hour <= 9 or 17 <= pickup_hour <= 19)) else 0
            is_airport = 1 if (req.PULocationID in self.airport_ids or req.DOLocationID in self.airport_ids) else 0
            minute_of_day = pickup_hour * 60 + dt.minute

            pu_speed = store.pu_speeds.get(req.PULocationID, store.global_speed_mph)
            do_speed = store.do_speeds.get(req.DOLocationID, store.global_speed_mph)
            pu_hour_speed = store.pu_hour_speeds.get((req.PULocationID, pickup_hour), pu_speed)
            route_speed = store.route_speeds.get((req.PULocationID, req.DOLocationID), pu_hour_speed)

            exp_route_min = min(180.0, max(1.0, (req.trip_distance / route_speed) * 60.0))
            exp_pu_hour_min = min(180.0, max(1.0, (req.trip_distance / pu_hour_speed) * 60.0))

            cols["trip_distance"][i] = req.trip_distance
            cols["passenger_count"][i] = req.passenger_count
            cols["pickup_hour"][i] = pickup_hour
            cols["pickup_dayofweek"][i] = pickup_dayofweek
            cols["is_weekend"][i] = is_weekend
            cols["is_rush_hour"][i] = is_rush
            cols["is_airport_trip"][i] = is_airport
            cols["pickup_minute_of_day"][i] = minute_of_day
            cols["PULocationID"][i] = req.PULocationID
            cols["DOLocationID"][i] = req.DOLocationID
            cols["RatecodeID"][i] = req.RatecodeID
            cols["VendorID"][i] = req.VendorID
            cols["route_rolling_7d_speed_mph"][i] = route_speed
            cols["pu_hour_rolling_7d_speed_mph"][i] = pu_hour_speed
            cols["pu_rolling_7d_speed_mph"][i] = pu_speed
            cols["do_rolling_7d_speed_mph"][i] = do_speed
            cols["route_trip_count_7d"][i] = 10.0 if (req.PULocationID, req.DOLocationID) in store.route_speeds else 0.0
            cols["expected_duration_route_min"][i] = exp_route_min
            cols["expected_duration_pu_hour_min"][i] = exp_pu_hour_min

        return pd.DataFrame(cols, copy=False)

    # --- Layer 4 (Innermost): Timeout ---
    def _build_infer_callable(self, X: pd.DataFrame) -> Callable[[], np.ndarray]:
        if self._custom_infer_fn is not None:
            return lambda: np.asarray(self._custom_infer_fn(X), dtype=np.float64)
        if self.model is not None:
            return lambda: np.asarray(self.model.predict(X), dtype=np.float64)
        raise RuntimeError("ML model is not loaded")

    def _infer_once_with_timeout(self, X: pd.DataFrame) -> np.ndarray:
        """Execute ML model prediction inside an 80ms hard timeout."""
        fn = self._build_infer_callable(X)
        future = self._executor.submit(fn)
        try:
            preds = future.result(timeout=self.timeout_ms / 1000.0)
        except FuturesTimeoutError as exc:
            future.cancel()
            raise TimeoutError(f"ML inference exceeded timeout SLA of {self.timeout_ms}ms") from exc
        return np.clip(preds, 1.0, 180.0)

    async def _infer_once_with_timeout_async(self, X: pd.DataFrame) -> np.ndarray:
        """Non-blocking async ML inference guarded by 80ms hard timeout."""
        fn = self._build_infer_callable(X)
        loop = asyncio.get_running_loop()
        try:
            preds = await asyncio.wait_for(
                loop.run_in_executor(self._executor, fn),
                timeout=self.timeout_ms / 1000.0,
            )
        except asyncio.TimeoutError as exc:
            raise TimeoutError(f"ML inference exceeded timeout SLA of {self.timeout_ms}ms") from exc
        return np.clip(preds, 1.0, 180.0)

    # --- Layer 3: Retry (on fast transient failures only; never blow SLA after timeout) ---
    def _infer_with_retry(self, X: pd.DataFrame) -> np.ndarray:
        """Retry at most once (10ms delay) on transient errors; immediately propagate TimeoutError."""
        last_exc: Exception | None = None
        for attempt in range(self.retry_attempts + 1):
            try:
                return self._infer_once_with_timeout(X)
            except TimeoutError:
                raise
            except Exception as exc:
                last_exc = exc
                if attempt < self.retry_attempts:
                    time.sleep(self.retry_delay_ms / 1000.0)
        assert last_exc is not None
        raise last_exc

    async def _infer_with_retry_async(self, X: pd.DataFrame) -> np.ndarray:
        """Async retry at most once (10ms delay) on transient errors; immediately propagate TimeoutError."""
        last_exc: Exception | None = None
        for attempt in range(self.retry_attempts + 1):
            try:
                return await self._infer_once_with_timeout_async(X)
            except TimeoutError:
                raise
            except Exception as exc:
                last_exc = exc
                if attempt < self.retry_attempts:
                    await asyncio.sleep(self.retry_delay_ms / 1000.0)
        assert last_exc is not None
        raise last_exc

    # --- Layer 2: Circuit Breaker ---
    def _infer_with_circuit_breaker(self, X: pd.DataFrame) -> np.ndarray:
        """Guard retry+timeout core with a 3-failure / 30s recovery circuit breaker."""
        if not self.circuit_breaker.allow_request():
            raise CircuitOpenError("Circuit breaker is OPEN; skipping ML model call")
        try:
            preds = self._infer_with_retry(X)
            self.circuit_breaker.record_success()
            return preds
        except Exception:
            self.circuit_breaker.record_failure()
            raise

    async def _infer_with_circuit_breaker_async(self, X: pd.DataFrame) -> np.ndarray:
        """Async circuit breaker guarding retry+timeout ML core."""
        if not self.circuit_breaker.allow_request():
            raise CircuitOpenError("Circuit breaker is OPEN; skipping ML model call")
        try:
            preds = await self._infer_with_retry_async(X)
            self.circuit_breaker.record_success()
            return preds
        except Exception:
            self.circuit_breaker.record_failure()
            raise

    def _fallback_predictions(self, trips: list[TripRequest], t0: float) -> list[TripPrediction]:
        state_str = self.circuit_breaker.state.value
        results: list[TripPrediction] = []
        for req in trips:
            dt = req.tpep_pickup_datetime
            eta = cpu_rule_fallback(
                trip_distance=req.trip_distance,
                pu_location_id=req.PULocationID,
                do_location_id=req.DOLocationID,
                pickup_hour=dt.hour if dt is not None else None,
                zone_speed_lookup=self.speed_store.route_speeds,
                pu_speed_lookup=self.speed_store.pu_speeds,
                default_speed_mph=self.fallback_default_speed_mph,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            results.append(
                TripPrediction(
                    predicted_duration_min=eta,
                    model_version="fallback-cpu-rule",
                    latency_ms=round(elapsed_ms, 3),
                    is_degraded=True,
                    circuit_state=state_str,
                )
            )
        return results

    # --- Layer 1 (Outermost): Fallback ---
    def predict_batch(self, trips: list[TripRequest]) -> list[TripPrediction]:
        """Run 4-layer fault-tolerant prediction: Fallback -> CircuitBreaker -> Retry -> Timeout."""
        t0 = time.perf_counter()
        X = self.build_feature_frame(trips)

        try:
            preds = self._infer_with_circuit_breaker(X)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            state_str = self.circuit_breaker.state.value
            return [
                TripPrediction(
                    predicted_duration_min=round(float(p), 3),
                    model_version=self.model_version,
                    latency_ms=round(elapsed_ms, 3),
                    is_degraded=False,
                    circuit_state=state_str,
                )
                for p in preds
            ]
        except Exception as exc:
            logger.error("Serving degraded to CPU fallback due to error: %s", exc)
            return self._fallback_predictions(trips, t0)

    async def predict_batch_async(self, trips: list[TripRequest]) -> list[TripPrediction]:
        """Non-blocking async 4-layer fault-tolerant prediction for FastAPI endpoints."""
        t0 = time.perf_counter()
        X = self.build_feature_frame(trips)

        try:
            preds = await self._infer_with_circuit_breaker_async(X)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            state_str = self.circuit_breaker.state.value
            return [
                TripPrediction(
                    predicted_duration_min=round(float(p), 3),
                    model_version=self.model_version,
                    latency_ms=round(elapsed_ms, 3),
                    is_degraded=False,
                    circuit_state=state_str,
                )
                for p in preds
            ]
        except Exception as exc:
            logger.error("Serving degraded to CPU fallback due to error: %s", exc)
            return self._fallback_predictions(trips, t0)


class TaxiETALitAPI(ls.LitAPI):
    """LitServe API supporting dynamic batching and 4-layer fault-tolerant inference."""

    def __init__(
        self,
        predictor: FaultTolerantPredictor | None = None,
        max_batch_size: int = 32,
        batch_timeout: float = 0.01,
    ) -> None:
        super().__init__(
            max_batch_size=max_batch_size,
            batch_timeout=batch_timeout,
            api_path="/predict",
        )
        self._injected_predictor = predictor
        self.predictor: FaultTolerantPredictor | None = predictor

    def setup(self, device: str) -> None:
        if self.predictor is None:
            self.predictor = FaultTolerantPredictor()
            self.predictor.load_from_registry()

    def decode_request(self, request: dict[str, Any] | list[dict[str, Any]]) -> list[TripRequest]:
        if isinstance(request, list):
            return [TripRequest(**item) for item in request]
        if "trips" in request:
            return BatchPredictRequest(**request).trips
        return [TripRequest(**request)]

    def batch(self, inputs: list[list[TripRequest]]) -> tuple[list[TripRequest], list[int]]:
        flat: list[TripRequest] = []
        lengths: list[int] = []
        for group in inputs:
            flat.extend(group)
            lengths.append(len(group))
        return flat, lengths

    def predict(self, batched_input: tuple[list[TripRequest], list[int]]) -> list[list[TripPrediction]]:
        assert self.predictor is not None
        flat_trips, lengths = batched_input
        preds = self.predictor.predict_batch(flat_trips)
        grouped: list[list[TripPrediction]] = []
        idx = 0
        for length in lengths:
            grouped.append(preds[idx : idx + length])
            idx += length
        return grouped

    def unbatch(self, output: list[list[TripPrediction]]) -> list[list[TripPrediction]]:
        return output

    def encode_response(self, output: list[TripPrediction]) -> dict[str, Any]:
        total_lat = max((p.latency_ms for p in output), default=0.0)
        return BatchPredictResponse(
            predictions=output,
            batch_size=len(output),
            total_latency_ms=round(total_lat, 3),
        ).model_dump()


def create_litserve_server(predictor: FaultTolerantPredictor | None = None) -> ls.LitServer:
    """Instantiate a LitServer with dynamic batching configured from `config/model_config.yaml`."""
    cfg = load_model_config()["serving"]
    api = TaxiETALitAPI(
        predictor=predictor,
        max_batch_size=int(cfg["max_batch_size"]),
        batch_timeout=float(cfg["batch_timeout_sec"]),
    )
    return ls.LitServer(api, accelerator="cpu", devices=1, timeout=False)


def create_fastapi_app(predictor: FaultTolerantPredictor | None = None) -> FastAPI:
    """Create a FastAPI app exposing `/predict` and `/health` backed by FaultTolerantPredictor."""
    app = FastAPI(title="NYC TLC Fault-Tolerant ETA Service", version="0.1.0")
    active_predictor = predictor or FaultTolerantPredictor()
    if predictor is None:
        try:
            active_predictor.load_from_registry()
        except Exception as exc:
            logger.warning("Startup model load deferred/degraded: %s", exc)

    app.state.predictor = active_predictor

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "model_version": active_predictor.model_version,
            "circuit_state": active_predictor.circuit_breaker.state.value,
        }

    @app.post("/predict")
    async def predict(request: Request) -> Any:
        t0 = time.perf_counter()
        raw = await request.json()
        try:
            if isinstance(raw, list):
                trips = [TripRequest.model_validate(item) for item in raw]
                preds = await active_predictor.predict_batch_async(trips)
                return [p.model_dump() for p in preds]
            if isinstance(raw, dict) and "trips" in raw:
                batch_req = BatchPredictRequest.model_validate(raw)
                preds = await active_predictor.predict_batch_async(batch_req.trips)
                total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                return BatchPredictResponse(
                    predictions=preds,
                    batch_size=len(preds),
                    total_latency_ms=total_ms,
                ).model_dump()
            trip = TripRequest.model_validate(raw)
            preds = await active_predictor.predict_batch_async([trip])
            return preds[0].model_dump()
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=exc.errors()) from exc

    return app


def main() -> None:
    """CLI entrypoint to run LitServe (default) or Uvicorn/FastAPI serving."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    cfg = load_model_config()["serving"]
    parser = argparse.ArgumentParser(description="Start fault-tolerant NYC Taxi ETA serving API.")
    parser.add_argument("--mode", choices=["litserve", "fastapi"], default="litserve")
    parser.add_argument("--host", default=str(cfg["host"]))
    parser.add_argument("--port", type=int, default=int(cfg["port"]))
    args = parser.parse_args()

    if args.mode == "litserve":
        server = create_litserve_server()
        server.run(host=args.host, port=args.port)
    else:
        import uvicorn

        uvicorn.run(create_fastapi_app(), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
