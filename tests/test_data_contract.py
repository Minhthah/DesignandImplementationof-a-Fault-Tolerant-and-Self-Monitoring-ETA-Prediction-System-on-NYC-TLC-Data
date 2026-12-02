"""Phase 1 & 2 Tests: Pandera Data Contract, Quarantine isolation, and Leak-Free DuckDB features."""

from __future__ import annotations

from datetime import datetime

import pandera.errors as pa_errors
import polars as pl
import pytest

from src.pipelines.feature_builder import assert_no_leakage_columns, build_features_from_polars
from src.pipelines.ingest_validate import quarantine_dataframe, validate_with_pandera


def _make_sample_trip_df() -> pl.DataFrame:
    """Create 2 clean rows and 6 rows that violate the data contract."""
    return pl.DataFrame(
        {
            "VendorID": [1, 2, 1, 1, 1, 2, 2, 1],
            "tpep_pickup_datetime": [
                datetime(2024, 1, 10, 8, 0, 0),
                datetime(2024, 1, 10, 9, 0, 0),
                datetime(2024, 1, 10, 10, 0, 0),  # negative fare (-899)
                datetime(2024, 1, 10, 11, 0, 0),  # 0 passengers
                datetime(2024, 1, 10, 12, 0, 0),  # null passengers
                datetime(2024, 1, 10, 13, 0, 0),  # extreme distance (312.722 miles)
                datetime(2024, 1, 10, 14, 30, 0),  # dropoff before pickup
                datetime(2024, 1, 10, 15, 0, 0),  # duration > 180 min
            ],
            "tpep_dropoff_datetime": [
                datetime(2024, 1, 10, 8, 15, 0),  # clean (15 min)
                datetime(2024, 1, 10, 9, 25, 0),  # clean (25 min)
                datetime(2024, 1, 10, 10, 10, 0),
                datetime(2024, 1, 10, 11, 12, 0),
                datetime(2024, 1, 10, 12, 10, 0),
                datetime(2024, 1, 10, 13, 20, 0),
                datetime(2024, 1, 10, 14, 15, 0),  # earlier than pickup!
                datetime(2024, 1, 10, 19, 0, 0),  # 240 min!
            ],
            "passenger_count": [1.0, 2.0, 1.0, 0.0, None, 1.0, 1.0, 1.0],
            "trip_distance": [3.2, 5.5, 2.0, 2.5, 1.8, 312.722, 2.0, 10.0],
            "RatecodeID": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            "PULocationID": [161, 132, 161, 237, 142, 161, 161, 138],
            "DOLocationID": [237, 161, 237, 161, 161, 237, 237, 161],
            "fare_amount": [16.5, 28.0, -899.0, 14.0, 12.0, 18.0, 15.0, 45.0],
        }
    )


def test_pandera_rejects_anomalies_directly() -> None:
    """Pandera schema must fail validation when dirty anomalies are present."""
    df = _make_sample_trip_df()
    with pytest.raises((pa_errors.SchemaError, pa_errors.SchemaErrors)):
        validate_with_pandera(df)


def test_quarantine_captures_100_percent_of_dirty_rows() -> None:
    """Quarantine pipeline must isolate all 6 dirty rows and report exact per-rule counts."""
    df = _make_sample_trip_df()
    result = quarantine_dataframe(df, year_month="test-sample")

    assert result.report["total_rows"] == 8
    assert result.curated_df.height == 2
    assert result.dirty_df.height == 6

    counts = result.report["rule_violation_counts"]
    assert counts["fare_amount_non_positive"] == 1
    assert counts["passenger_count_below_min"] == 1
    assert counts["passenger_count_null"] == 1
    assert counts["trip_distance_above_max"] == 1
    assert counts["dropoff_not_after_pickup"] == 1
    assert counts["trip_duration_above_max"] == 1

    # Curated subset must pass Pandera cleanly
    validated = validate_with_pandera(result.curated_df)
    assert validated.height == 2


def test_leakage_columns_are_blocked() -> None:
    """Post-trip columns must be rejected by feature contract validation."""
    for bad_col in ["total_amount", "tip_amount", "tolls_amount", "tpep_dropoff_datetime", "fare_amount"]:
        with pytest.raises(ValueError, match="Leakage columns detected"):
            assert_no_leakage_columns(["trip_distance", bad_col])


def test_duckdb_feature_builder_has_zero_future_leakage() -> None:
    """A trip picking up before earlier trips drop off must NOT observe those future speeds."""
    # Create 6 trips on route (100 -> 200):
    # - 5 trips on Jan 10 08:00..08:20 (fast 30 mph -> avail_hour 09:00)
    # - 1 overlapping trip at Jan 10 08:10 (must NOT see 08:20 dropoffs, falls back to 14.0 prior)
    # - 1 subsequent trip at Jan 10 09:15 (CAN see 09:00 completed trips -> ~30 mph)
    rows = []
    for i in range(5):
        rows.append(
            {
                "tpep_pickup_datetime": datetime(2024, 1, 10, 8, i, 0),
                "tpep_dropoff_datetime": datetime(2024, 1, 10, 8, i + 10, 0),
                "trip_duration_min": 10.0,
                "trip_distance": 5.0,  # 30 mph
                "passenger_count": 1.0,
                "PULocationID": 100,
                "DOLocationID": 200,
                "RatecodeID": 1,
                "VendorID": 1,
            }
        )
    # Overlapping probe at 08:10 (before any trip reached avail_hour 09:00)
    rows.append(
        {
            "tpep_pickup_datetime": datetime(2024, 1, 10, 8, 10, 0),
            "tpep_dropoff_datetime": datetime(2024, 1, 10, 8, 25, 0),
            "trip_duration_min": 15.0,
            "trip_distance": 3.0,
            "passenger_count": 1.0,
            "PULocationID": 100,
            "DOLocationID": 200,
            "RatecodeID": 1,
            "VendorID": 1,
        }
    )
    # Post-completion probe at 09:15 (after 09:00 avail_hour)
    rows.append(
        {
            "tpep_pickup_datetime": datetime(2024, 1, 10, 9, 15, 0),
            "tpep_dropoff_datetime": datetime(2024, 1, 10, 9, 25, 0),
            "trip_duration_min": 10.0,
            "trip_distance": 5.0,
            "passenger_count": 1.0,
            "PULocationID": 100,
            "DOLocationID": 200,
            "RatecodeID": 1,
            "VendorID": 1,
        }
    )

    feats = build_features_from_polars(pl.DataFrame(rows)).sort("tpep_pickup_datetime")
    assert "tpep_dropoff_datetime" not in feats.columns

    # Row at 08:10 must NOT see 30 mph yet (falls back to 14.0 prior)
    probe_early = feats.filter(pl.col("tpep_pickup_datetime") == datetime(2024, 1, 10, 8, 10, 0))
    assert probe_early["route_rolling_7d_speed_mph"][0] == pytest.approx(14.0)

    # Row at 09:15 sees completed trips from 08:xx -> ~26-30 mph (> 20 mph)
    probe_late = feats.filter(pl.col("tpep_pickup_datetime") == datetime(2024, 1, 10, 9, 15, 0))
    assert probe_late["route_rolling_7d_speed_mph"][0] > 20.0
