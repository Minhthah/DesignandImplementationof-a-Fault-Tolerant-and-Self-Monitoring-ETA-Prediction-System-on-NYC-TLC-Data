"""Phase 2: Leak-free historical & temporal feature engineering using DuckDB ASOF JOIN + rolling 7-day windows."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import duckdb
import polars as pl
from prefect import flow, task

from src.config import load_data_contract, load_model_config, resolve_project_path

logger = logging.getLogger(__name__)


def _create_feature_sql(
    window_days: int,
    min_trips: int,
    global_speed: float,
    airport_ids_sql: str,
) -> str:
    """Build DuckDB SQL computing strictly past-only 7-day rolling speeds via completed-trip avail_hour."""
    return f"""
    WITH base_trips AS (
        SELECT
            tpep_pickup_datetime,
            tpep_dropoff_datetime,
            CAST(trip_duration_min AS DOUBLE) AS trip_duration_min,
            CAST(trip_distance AS DOUBLE) AS trip_distance,
            CAST(passenger_count AS DOUBLE) AS passenger_count,
            CAST(PULocationID AS INTEGER) AS PULocationID,
            CAST(DOLocationID AS INTEGER) AS DOLocationID,
            COALESCE(CAST(RatecodeID AS INTEGER), 1) AS RatecodeID,
            COALESCE(CAST(VendorID AS INTEGER), 1) AS VendorID,
            CAST(EXTRACT('hour' FROM tpep_pickup_datetime) AS INTEGER) AS pickup_hour,
            CAST(EXTRACT('isodow' FROM tpep_pickup_datetime) - 1 AS INTEGER) AS pickup_dayofweek,
            CAST(EXTRACT('minute' FROM tpep_pickup_datetime) AS INTEGER) AS pickup_minute,
            source_month
        FROM raw_curated_trips
    ),
    route_hourly AS (
        SELECT
            PULocationID,
            DOLocationID,
            date_trunc('hour', tpep_dropoff_datetime) + INTERVAL '1 hour' AS avail_hour,
            SUM(trip_distance) AS dist_sum,
            SUM(trip_duration_min) AS dur_sum,
            COUNT(*) AS cnt
        FROM base_trips
        GROUP BY 1, 2, 3
    ),
    route_rolling AS (
        SELECT
            PULocationID,
            DOLocationID,
            avail_hour,
            SUM(dist_sum) OVER (
                PARTITION BY PULocationID, DOLocationID
                ORDER BY avail_hour
                RANGE BETWEEN INTERVAL '{window_days} days' PRECEDING AND INTERVAL '0 seconds' PRECEDING
            ) AS dist_win,
            SUM(dur_sum) OVER (
                PARTITION BY PULocationID, DOLocationID
                ORDER BY avail_hour
                RANGE BETWEEN INTERVAL '{window_days} days' PRECEDING AND INTERVAL '0 seconds' PRECEDING
            ) AS dur_win,
            SUM(cnt) OVER (
                PARTITION BY PULocationID, DOLocationID
                ORDER BY avail_hour
                RANGE BETWEEN INTERVAL '{window_days} days' PRECEDING AND INTERVAL '0 seconds' PRECEDING
            ) AS cnt_win
        FROM route_hourly
    ),
    pu_hour_hourly AS (
        SELECT
            PULocationID,
            pickup_hour,
            date_trunc('hour', tpep_dropoff_datetime) + INTERVAL '1 hour' AS avail_hour,
            SUM(trip_distance) AS dist_sum,
            SUM(trip_duration_min) AS dur_sum,
            COUNT(*) AS cnt
        FROM base_trips
        GROUP BY 1, 2, 3
    ),
    pu_hour_rolling AS (
        SELECT
            PULocationID,
            pickup_hour,
            avail_hour,
            SUM(dist_sum) OVER (
                PARTITION BY PULocationID, pickup_hour
                ORDER BY avail_hour
                RANGE BETWEEN INTERVAL '{window_days} days' PRECEDING AND INTERVAL '0 seconds' PRECEDING
            ) AS dist_win,
            SUM(dur_sum) OVER (
                PARTITION BY PULocationID, pickup_hour
                ORDER BY avail_hour
                RANGE BETWEEN INTERVAL '{window_days} days' PRECEDING AND INTERVAL '0 seconds' PRECEDING
            ) AS dur_win,
            SUM(cnt) OVER (
                PARTITION BY PULocationID, pickup_hour
                ORDER BY avail_hour
                RANGE BETWEEN INTERVAL '{window_days} days' PRECEDING AND INTERVAL '0 seconds' PRECEDING
            ) AS cnt_win
        FROM pu_hour_hourly
    ),
    pu_hourly AS (
        SELECT
            PULocationID,
            date_trunc('hour', tpep_dropoff_datetime) + INTERVAL '1 hour' AS avail_hour,
            SUM(trip_distance) AS dist_sum,
            SUM(trip_duration_min) AS dur_sum,
            COUNT(*) AS cnt
        FROM base_trips
        GROUP BY 1, 2
    ),
    pu_rolling AS (
        SELECT
            PULocationID,
            avail_hour,
            SUM(dist_sum) OVER (
                PARTITION BY PULocationID
                ORDER BY avail_hour
                RANGE BETWEEN INTERVAL '{window_days} days' PRECEDING AND INTERVAL '0 seconds' PRECEDING
            ) AS dist_win,
            SUM(dur_sum) OVER (
                PARTITION BY PULocationID
                ORDER BY avail_hour
                RANGE BETWEEN INTERVAL '{window_days} days' PRECEDING AND INTERVAL '0 seconds' PRECEDING
            ) AS dur_win,
            SUM(cnt) OVER (
                PARTITION BY PULocationID
                ORDER BY avail_hour
                RANGE BETWEEN INTERVAL '{window_days} days' PRECEDING AND INTERVAL '0 seconds' PRECEDING
            ) AS cnt_win
        FROM pu_hourly
    ),
    do_hourly AS (
        SELECT
            DOLocationID,
            date_trunc('hour', tpep_dropoff_datetime) + INTERVAL '1 hour' AS avail_hour,
            SUM(trip_distance) AS dist_sum,
            SUM(trip_duration_min) AS dur_sum,
            COUNT(*) AS cnt
        FROM base_trips
        GROUP BY 1, 2
    ),
    do_rolling AS (
        SELECT
            DOLocationID,
            avail_hour,
            SUM(dist_sum) OVER (
                PARTITION BY DOLocationID
                ORDER BY avail_hour
                RANGE BETWEEN INTERVAL '{window_days} days' PRECEDING AND INTERVAL '0 seconds' PRECEDING
            ) AS dist_win,
            SUM(dur_sum) OVER (
                PARTITION BY DOLocationID
                ORDER BY avail_hour
                RANGE BETWEEN INTERVAL '{window_days} days' PRECEDING AND INTERVAL '0 seconds' PRECEDING
            ) AS dur_win,
            SUM(cnt) OVER (
                PARTITION BY DOLocationID
                ORDER BY avail_hour
                RANGE BETWEEN INTERVAL '{window_days} days' PRECEDING AND INTERVAL '0 seconds' PRECEDING
            ) AS cnt_win
        FROM do_hourly
    ),
    joined AS (
        SELECT
            b.source_month,
            b.tpep_pickup_datetime,
            b.trip_duration_min,
            b.trip_distance,
            b.passenger_count,
            b.pickup_hour,
            b.pickup_dayofweek,
            CASE WHEN b.pickup_dayofweek >= 5 THEN 1 ELSE 0 END AS is_weekend,
            CASE
                WHEN b.pickup_dayofweek < 5 AND ((b.pickup_hour BETWEEN 7 AND 9) OR (b.pickup_hour BETWEEN 17 AND 19))
                THEN 1 ELSE 0
            END AS is_rush_hour,
            CASE
                WHEN b.PULocationID IN ({airport_ids_sql}) OR b.DOLocationID IN ({airport_ids_sql})
                THEN 1 ELSE 0
            END AS is_airport_trip,
            (b.pickup_hour * 60 + b.pickup_minute) AS pickup_minute_of_day,
            b.PULocationID,
            b.DOLocationID,
            b.RatecodeID,
            b.VendorID,
            CASE
                WHEN pu.avail_hour IS NOT NULL
                     AND (b.tpep_pickup_datetime - pu.avail_hour) <= INTERVAL '{window_days} days'
                     AND pu.cnt_win >= {min_trips}
                     AND pu.dur_win > 0
                THEN LEAST(60.0, GREATEST(2.0, (pu.dist_win / pu.dur_win) * 60.0))
                ELSE {global_speed}
            END AS pu_rolling_7d_speed_mph,
            CASE
                WHEN do_r.avail_hour IS NOT NULL
                     AND (b.tpep_pickup_datetime - do_r.avail_hour) <= INTERVAL '{window_days} days'
                     AND do_r.cnt_win >= {min_trips}
                     AND do_r.dur_win > 0
                THEN LEAST(60.0, GREATEST(2.0, (do_r.dist_win / do_r.dur_win) * 60.0))
                ELSE {global_speed}
            END AS do_rolling_7d_speed_mph,
            CASE
                WHEN puh.avail_hour IS NOT NULL
                     AND (b.tpep_pickup_datetime - puh.avail_hour) <= INTERVAL '{window_days} days'
                     AND puh.cnt_win >= {min_trips}
                     AND puh.dur_win > 0
                THEN LEAST(60.0, GREATEST(2.0, (puh.dist_win / puh.dur_win) * 60.0))
                ELSE NULL
            END AS _raw_pu_hour_speed,
            CASE
                WHEN r.avail_hour IS NOT NULL
                     AND (b.tpep_pickup_datetime - r.avail_hour) <= INTERVAL '{window_days} days'
                     AND r.cnt_win >= {min_trips}
                     AND r.dur_win > 0
                THEN LEAST(60.0, GREATEST(2.0, (r.dist_win / r.dur_win) * 60.0))
                ELSE NULL
            END AS _raw_route_speed,
            CASE
                WHEN r.avail_hour IS NOT NULL
                     AND (b.tpep_pickup_datetime - r.avail_hour) <= INTERVAL '{window_days} days'
                THEN CAST(r.cnt_win AS INTEGER)
                ELSE 0
            END AS route_trip_count_7d
        FROM base_trips b
        ASOF LEFT JOIN route_rolling r
            ON b.PULocationID = r.PULocationID
           AND b.DOLocationID = r.DOLocationID
           AND b.tpep_pickup_datetime >= r.avail_hour
        ASOF LEFT JOIN pu_hour_rolling puh
            ON b.PULocationID = puh.PULocationID
           AND b.pickup_hour = puh.pickup_hour
           AND b.tpep_pickup_datetime >= puh.avail_hour
        ASOF LEFT JOIN pu_rolling pu
            ON b.PULocationID = pu.PULocationID
           AND b.tpep_pickup_datetime >= pu.avail_hour
        ASOF LEFT JOIN do_rolling do_r
            ON b.DOLocationID = do_r.DOLocationID
           AND b.tpep_pickup_datetime >= do_r.avail_hour
    ),
    final_features AS (
        SELECT
            source_month,
            tpep_pickup_datetime,
            trip_duration_min,
            trip_distance,
            passenger_count,
            pickup_hour,
            pickup_dayofweek,
            is_weekend,
            is_rush_hour,
            is_airport_trip,
            pickup_minute_of_day,
            PULocationID,
            DOLocationID,
            RatecodeID,
            VendorID,
            COALESCE(_raw_pu_hour_speed, pu_rolling_7d_speed_mph) AS pu_hour_rolling_7d_speed_mph,
            COALESCE(_raw_route_speed, COALESCE(_raw_pu_hour_speed, pu_rolling_7d_speed_mph)) AS route_rolling_7d_speed_mph,
            pu_rolling_7d_speed_mph,
            do_rolling_7d_speed_mph,
            route_trip_count_7d
        FROM joined
    )
    SELECT
        *,
        LEAST(180.0, GREATEST(1.0, (trip_distance / route_rolling_7d_speed_mph) * 60.0)) AS expected_duration_route_min,
        LEAST(180.0, GREATEST(1.0, (trip_distance / pu_hour_rolling_7d_speed_mph) * 60.0)) AS expected_duration_pu_hour_min
    FROM final_features
    """


def assert_no_leakage_columns(columns: list[str], contract: dict[str, Any] | None = None) -> None:
    """Verify no post-trip leakage columns appear in model feature columns."""
    cfg = contract or load_data_contract()
    forbidden = set(cfg["leakage_columns"])
    leaked = [col for col in columns if col in forbidden]
    if leaked:
        raise ValueError(f"Leakage columns detected in features: {leaked}")


@task(name="build_features_duckdb")
def build_features_for_months(
    months: list[str] | None = None,
    contract: dict[str, Any] | None = None,
    model_cfg: dict[str, Any] | None = None,
) -> dict[str, Path]:
    """Compute leak-free historical and temporal features via DuckDB across curated monthly Parquet files."""
    data_cfg = contract or load_data_contract()
    mdl_cfg = model_cfg or load_model_config()

    target_months = months or list(data_cfg["dataset"]["default_months"])
    curated_dir = resolve_project_path(data_cfg["paths"]["curated_dir"])
    curated_dir.mkdir(parents=True, exist_ok=True)

    feat_cfg = mdl_cfg["features"]
    window_days = int(feat_cfg["rolling_window_days"])
    min_trips = int(feat_cfg["min_route_trips_for_speed"])
    global_speed = float(feat_cfg["global_prior_speed_mph"])
    airport_ids_sql = ", ".join(str(int(x)) for x in feat_cfg["airport_location_ids"])

    # Verify model feature columns have zero leakage columns
    assert_no_leakage_columns(list(feat_cfg["feature_columns"]), data_cfg)

    select_parts: list[str] = []
    for ym in target_months:
        path = curated_dir / f"yellow_tripdata_{ym}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"Curated parquet not found for {ym}: {path}")
        escaped_path = str(path).replace("\\", "/").replace("'", "''")
        select_parts.append(
            f"""
            SELECT
                tpep_pickup_datetime,
                tpep_dropoff_datetime,
                trip_duration_min,
                trip_distance,
                passenger_count,
                PULocationID,
                DOLocationID,
                RatecodeID,
                VendorID,
                '{ym}' AS source_month
            FROM read_parquet('{escaped_path}')
            """
        )

    union_sql = "\nUNION ALL\n".join(select_parts)
    feature_sql = _create_feature_sql(window_days, min_trips, global_speed, airport_ids_sql)

    con = duckdb.connect(database=":memory:")
    try:
        con.execute("SET threads TO 4;")
        con.execute(f"CREATE TEMP TABLE raw_curated_trips AS {union_sql};")
        logger.info("Running DuckDB ASOF JOIN + 7-day rolling feature query across %s...", target_months)
        con.execute(f"CREATE TEMP TABLE computed_features AS {feature_sql};")

        output_paths: dict[str, Path] = {}
        for ym in target_months:
            out_path = curated_dir / f"features_{ym}.parquet"
            escaped_out = str(out_path).replace("\\", "/").replace("'", "''")
            con.execute(
                f"""
                COPY (
                    SELECT * EXCLUDE (source_month)
                    FROM computed_features
                    WHERE source_month = '{ym}'
                ) TO '{escaped_out}' (FORMAT PARQUET, COMPRESSION ZSTD);
                """
            )
            row_count = con.execute(
                f"SELECT COUNT(*) FROM computed_features WHERE source_month = '{ym}'"
            ).fetchone()[0]
            logger.info("Saved %d leak-free feature rows -> %s", row_count, out_path)
            output_paths[ym] = out_path

        # Export latest online serving speed lookups from training month (no future leakage)
        train_month = mdl_cfg["data_split"]["train_month"]
        train_cutoff = mdl_cfg["data_split"]["val_end_exclusive"]
        lookup_path = curated_dir / "speed_lookup.parquet"
        escaped_lookup = str(lookup_path).replace("\\", "/").replace("'", "''")
        con.execute(
            f"""
            COPY (
                WITH train_slice AS (
                    SELECT *
                    FROM raw_curated_trips
                    WHERE source_month = '{train_month}'
                      AND tpep_dropoff_datetime < TIMESTAMP '{train_cutoff}'
                      AND tpep_dropoff_datetime >= TIMESTAMP '{train_cutoff}' - INTERVAL '{window_days} days'
                ),
                route_agg AS (
                    SELECT
                        'route' AS level,
                        PULocationID,
                        DOLocationID,
                        -1 AS pickup_hour,
                        LEAST(60.0, GREATEST(2.0, (SUM(trip_distance) / SUM(trip_duration_min)) * 60.0)) AS speed_mph,
                        CAST(COUNT(*) AS INTEGER) AS trip_count
                    FROM train_slice
                    GROUP BY PULocationID, DOLocationID
                    HAVING COUNT(*) >= {min_trips} AND SUM(trip_duration_min) > 0
                ),
                pu_hour_agg AS (
                    SELECT
                        'pu_hour' AS level,
                        PULocationID,
                        -1 AS DOLocationID,
                        CAST(EXTRACT('hour' FROM tpep_pickup_datetime) AS INTEGER) AS pickup_hour,
                        LEAST(60.0, GREATEST(2.0, (SUM(trip_distance) / SUM(trip_duration_min)) * 60.0)) AS speed_mph,
                        CAST(COUNT(*) AS INTEGER) AS trip_count
                    FROM train_slice
                    GROUP BY PULocationID, CAST(EXTRACT('hour' FROM tpep_pickup_datetime) AS INTEGER)
                    HAVING COUNT(*) >= {min_trips} AND SUM(trip_duration_min) > 0
                ),
                pu_agg AS (
                    SELECT
                        'pu' AS level,
                        PULocationID,
                        -1 AS DOLocationID,
                        -1 AS pickup_hour,
                        LEAST(60.0, GREATEST(2.0, (SUM(trip_distance) / SUM(trip_duration_min)) * 60.0)) AS speed_mph,
                        CAST(COUNT(*) AS INTEGER) AS trip_count
                    FROM train_slice
                    GROUP BY PULocationID
                    HAVING COUNT(*) >= {min_trips} AND SUM(trip_duration_min) > 0
                ),
                do_agg AS (
                    SELECT
                        'do' AS level,
                        -1 AS PULocationID,
                        DOLocationID,
                        -1 AS pickup_hour,
                        LEAST(60.0, GREATEST(2.0, (SUM(trip_distance) / SUM(trip_duration_min)) * 60.0)) AS speed_mph,
                        CAST(COUNT(*) AS INTEGER) AS trip_count
                    FROM train_slice
                    GROUP BY DOLocationID
                    HAVING COUNT(*) >= {min_trips} AND SUM(trip_duration_min) > 0
                )
                SELECT * FROM route_agg
                UNION ALL SELECT * FROM pu_hour_agg
                UNION ALL SELECT * FROM pu_agg
                UNION ALL SELECT * FROM do_agg
            ) TO '{escaped_lookup}' (FORMAT PARQUET, COMPRESSION ZSTD);
            """
        )
        logger.info("Exported online serving speed lookup -> %s", lookup_path)
        output_paths["speed_lookup"] = lookup_path
        return output_paths
    finally:
        con.close()


def build_features_from_polars(
    df: pl.DataFrame,
    model_cfg: dict[str, Any] | None = None,
) -> pl.DataFrame:
    """Run the exact DuckDB leak-free feature builder in-memory on a Polars DataFrame (for tests)."""
    mdl_cfg = model_cfg or load_model_config()
    feat_cfg = mdl_cfg["features"]
    window_days = int(feat_cfg["rolling_window_days"])
    min_trips = int(feat_cfg["min_route_trips_for_speed"])
    global_speed = float(feat_cfg["global_prior_speed_mph"])
    airport_ids_sql = ", ".join(str(int(x)) for x in feat_cfg["airport_location_ids"])

    prepared = df.with_columns(
        pl.lit("in_memory").alias("source_month"),
        pl.col("tpep_pickup_datetime").cast(pl.Datetime("us")),
        pl.col("tpep_dropoff_datetime").cast(pl.Datetime("us")),
    )
    if "RatecodeID" not in prepared.columns:
        prepared = prepared.with_columns(pl.lit(1).alias("RatecodeID"))
    if "VendorID" not in prepared.columns:
        prepared = prepared.with_columns(pl.lit(1).alias("VendorID"))

    sql = _create_feature_sql(window_days, min_trips, global_speed, airport_ids_sql)
    con = duckdb.connect(database=":memory:")
    try:
        con.register("raw_curated_trips", prepared.to_arrow())
        arrow_out = con.sql(sql).to_arrow_table()
        return pl.from_arrow(arrow_out).drop("source_month")
    finally:
        con.close()


@flow(name="nyc-tlc-feature-builder")
def feature_builder_flow(months: list[str] | None = None) -> dict[str, str]:
    """Prefect flow executing DuckDB leak-free feature engineering."""
    paths = build_features_for_months(months)
    return {k: str(v) for k, v in paths.items()}


def main() -> None:
    """CLI entrypoint for Phase 2 feature building."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = argparse.ArgumentParser(description="Build leak-free DuckDB features from curated NYC TLC data.")
    parser.add_argument(
        "--months",
        nargs="+",
        default=None,
        help="Months in YYYY-MM format (defaults to config/data_contract.yaml default_months).",
    )
    args = parser.parse_args()
    outputs = feature_builder_flow(args.months)
    for key, val in outputs.items():
        print(f"{key}: {val}")


if __name__ == "__main__":
    main()
