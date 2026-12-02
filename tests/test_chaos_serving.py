"""Phase 5 Chaos Serving Tests: 80ms timeout, retry, 3-error circuit breaker, and CPU fallback < 100ms."""

from __future__ import annotations

import time
from datetime import datetime

import numpy as np
from fastapi.testclient import TestClient

from src.serving.fallback import cpu_rule_fallback
from src.serving.server import (
    CircuitState,
    FaultTolerantPredictor,
    SpeedLookupStore,
    TaxiETALitAPI,
    TripRequest,
    create_fastapi_app,
)


def _sample_payload() -> dict:
    return {
        "trip_distance": 5.0,
        "passenger_count": 2.0,
        "PULocationID": 161,
        "DOLocationID": 237,
        "tpep_pickup_datetime": "2024-02-15T18:00:00",
        "RatecodeID": 1,
        "VendorID": 2,
    }


def test_hung_model_timeout_triggers_fallback_under_100ms() -> None:
    """When ML core sleeps 200ms (> 80ms timeout), /predict must return HTTP 200 < 100ms with is_degraded=True."""

    def slow_hung_model(X):
        time.sleep(0.200)
        return np.full(len(X), 99.0)

    store = SpeedLookupStore(route_speeds={(161, 237): 12.0})
    predictor = FaultTolerantPredictor(
        model_version="chaos-hung-v1",
        speed_store=store,
        infer_fn=slow_hung_model,
    )
    app = create_fastapi_app(predictor=predictor)
    client = TestClient(app)
    # Warm up FastAPI/AnyIO ASGI worker pool (mirrors live server readiness probe)
    assert client.get("/health").status_code == 200

    t0 = time.perf_counter()
    resp = client.post("/predict", json=_sample_payload())
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert resp.status_code == 200
    body = resp.json()
    assert body["is_degraded"] is True
    assert body["model_version"] == "fallback-cpu-rule"
    assert elapsed_ms < 100.0, f"Latency {elapsed_ms:.2f}ms breached 100ms SLA!"
    expected_cpu_eta = cpu_rule_fallback(
        trip_distance=5.0,
        pu_location_id=161,
        do_location_id=237,
        pickup_hour=18,
        zone_speed_lookup=store.route_speeds,
    )
    assert body["predicted_duration_min"] == expected_cpu_eta


def test_transient_error_recovers_via_retry() -> None:
    """A single transient RuntimeError must recover on retry (1x) with is_degraded=False."""
    calls = {"count": 0}

    def flaky_once(X):
        calls["count"] += 1
        if calls["count"] == 1:
            raise RuntimeError("Transient inference glitch")
        return np.full(len(X), 19.5)

    predictor = FaultTolerantPredictor(model_version="flaky-v1", infer_fn=flaky_once)
    client = TestClient(create_fastapi_app(predictor=predictor))

    resp = client.post("/predict", json=_sample_payload())
    assert resp.status_code == 200
    body = resp.json()
    assert calls["count"] == 2
    assert body["is_degraded"] is False
    assert body["predicted_duration_min"] == 19.5


def test_runtime_error_and_circuit_breaker_open_after_3_consecutive_failures() -> None:
    """3 consecutive failures must trip Circuit Breaker OPEN so 4th call bypasses ML core completely."""
    calls = {"count": 0}

    def always_failing_model(X):
        calls["count"] += 1
        raise RuntimeError("Critical ML engine failure")

    predictor = FaultTolerantPredictor(model_version="broken-v1", infer_fn=always_failing_model)
    client = TestClient(create_fastapi_app(predictor=predictor))

    # First 3 requests each try 1 + 1 retry = 2 calls => 6 total calls, opening circuit
    for _ in range(3):
        resp = client.post("/predict", json=_sample_payload())
        assert resp.status_code == 200
        assert resp.json()["is_degraded"] is True

    assert calls["count"] == 6
    assert predictor.circuit_breaker.state == CircuitState.OPEN

    # 4th request must short-circuit directly to fallback without invoking always_failing_model
    t0 = time.perf_counter()
    resp4 = client.post("/predict", json=_sample_payload())
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert resp4.status_code == 200
    assert resp4.json()["is_degraded"] is True
    assert resp4.json()["circuit_state"] == "open"
    assert calls["count"] == 6
    assert elapsed_ms < 25.0


def test_litserve_dynamic_batch_contract() -> None:
    """TaxiETALitAPI batch/predict/unbatch pipeline handles multiple requests cleanly."""
    predictor = FaultTolerantPredictor(
        model_version="litserve-test-v1",
        infer_fn=lambda X: X["trip_distance"].to_numpy() * 4.0,
    )
    api = TaxiETALitAPI(predictor=predictor, max_batch_size=32, batch_timeout=0.01)
    api.setup("cpu")

    req1 = api.decode_request(_sample_payload())
    req2 = api.decode_request({"trips": [_sample_payload(), _sample_payload()]})
    batched = api.batch([req1, req2])
    predicted = api.predict(batched)
    unbatched = api.unbatch(predicted)
    encoded_0 = api.encode_response(unbatched[0])
    encoded_1 = api.encode_response(unbatched[1])

    assert encoded_0["batch_size"] == 1
    assert encoded_1["batch_size"] == 2
    assert encoded_0["predictions"][0]["predicted_duration_min"] == 20.0
    assert encoded_0["predictions"][0]["is_degraded"] is False
