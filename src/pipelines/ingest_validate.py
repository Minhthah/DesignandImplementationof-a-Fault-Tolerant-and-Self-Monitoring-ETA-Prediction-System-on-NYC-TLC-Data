"""Phase 1: NYC TLC Yellow Taxi ingestion, explicit Pandera validation, and quarantine pipeline."""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import pandera.polars as pa
import polars as pl
from prefect import flow, task

from src.config import load_data_contract, resolve_project_path

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class QuarantineResult:
    """Output summary from validating and splitting a dataset against the data contract."""

    curated_df: pl.DataFrame
    dirty_df: pl.DataFrame
    report: dict[str, Any]


def build_pandera_schema(contract: dict[str, Any] | None = None) -> pa.DataFrameSchema:
    """Build an explicit Pandera Polars DataFrameSchema from `config/data_contract.yaml`."""
    cfg = contract or load_data_contract()
    rules = cfg["rules"]
    target_cfg = cfg["target"]

    fare_cfg = rules["fare_amount"]
    pax_cfg = rules["passenger_count"]
    dist_cfg = rules["trip_distance"]
    pu_cfg = rules["pu_location_id"]
    do_cfg = rules["do_location_id"]

    columns: dict[str, pa.Column] = {
        "tpep_pickup_datetime": pa.Column(pl.Datetime("us"), nullable=False, coerce=True),
        "tpep_dropoff_datetime": pa.Column(pl.Datetime("us"), nullable=False, coerce=True),
        "fare_amount": pa.Column(
            float,
            checks=[
                pa.Check.gt(float(fare_cfg["min_exclusive"])),
                pa.Check.le(float(fare_cfg["max_inclusive"])),
            ],
            nullable=bool(fare_cfg["nullable"]),
            coerce=True,
        ),
        "passenger_count": pa.Column(
            float,
            checks=[
                pa.Check.ge(float(pax_cfg["min_inclusive"])),
                pa.Check.le(float(pax_cfg["max_inclusive"])),
            ],
            nullable=bool(pax_cfg["nullable"]),
            coerce=True,
        ),
        "trip_distance": pa.Column(
            float,
            checks=[
                pa.Check.gt(float(dist_cfg["min_exclusive"])),
                pa.Check.le(float(dist_cfg["max_inclusive"])),
            ],
            nullable=bool(dist_cfg["nullable"]),
            coerce=True,
        ),
        "PULocationID": pa.Column(
            int,
            checks=[
                pa.Check.ge(int(pu_cfg["min_inclusive"])),
                pa.Check.le(int(pu_cfg["max_inclusive"])),
            ],
            nullable=bool(pu_cfg["nullable"]),
            coerce=True,
        ),
        "DOLocationID": pa.Column(
            int,
            checks=[
                pa.Check.ge(int(do_cfg["min_inclusive"])),
                pa.Check.le(int(do_cfg["max_inclusive"])),
            ],
            nullable=bool(do_cfg["nullable"]),
            coerce=True,
        ),
        target_cfg["column"]: pa.Column(
            float,
            checks=[
                pa.Check.ge(float(target_cfg["min_minutes"])),
                pa.Check.le(float(target_cfg["max_minutes"])),
            ],
            nullable=False,
            coerce=True,
        ),
    }

    df_checks: list[pa.Check] = []
    if rules.get("dropoff_after_pickup", {}).get("enabled", True):
        df_checks.append(
            pa.Check(
                lambda data: data.lazyframe.select(
                    pl.col("tpep_dropoff_datetime") > pl.col("tpep_pickup_datetime")
                ),
                name="dropoff_after_pickup",
            )
        )

    return pa.DataFrameSchema(columns=columns, checks=df_checks, strict=False)


def prepare_with_duration(df: pl.DataFrame, target_col: str = "trip_duration_min") -> pl.DataFrame:
    """Normalize datetime precision to microseconds and compute `trip_duration_min` in Polars."""
    normalized = df.with_columns(
        pl.col("tpep_pickup_datetime").cast(pl.Datetime("us")),
        pl.col("tpep_dropoff_datetime").cast(pl.Datetime("us")),
    )
    if target_col not in normalized.columns:
        normalized = normalized.with_columns(
            (
                (pl.col("tpep_dropoff_datetime") - pl.col("tpep_pickup_datetime"))
                .dt.total_seconds()
                .cast(pl.Float64)
                / 60.0
            ).alias(target_col)
        )
    return normalized


def validate_with_pandera(df: pl.DataFrame, contract: dict[str, Any] | None = None) -> pl.DataFrame:
    """Validate a Polars DataFrame directly using the Pandera DataFrameSchema."""
    cfg = contract or load_data_contract()
    prepared = prepare_with_duration(df, target_col=cfg["target"]["column"])
    schema = build_pandera_schema(cfg)
    return schema.validate(prepared, lazy=True)


def _rule_violation_expressions(cfg: dict[str, Any]) -> dict[str, pl.Expr]:
    """Construct vectorized Polars boolean expressions identifying each rule violation."""
    rules = cfg["rules"]
    target_cfg = cfg["target"]
    target_col = target_cfg["column"]

    fare_cfg = rules["fare_amount"]
    pax_cfg = rules["passenger_count"]
    dist_cfg = rules["trip_distance"]
    pu_cfg = rules["pu_location_id"]
    do_cfg = rules["do_location_id"]

    return {
        "fare_amount_null": pl.col("fare_amount").is_null(),
        "fare_amount_non_positive": pl.col("fare_amount").is_not_null()
        & (pl.col("fare_amount") <= float(fare_cfg["min_exclusive"])),
        "fare_amount_above_max": pl.col("fare_amount").is_not_null()
        & (pl.col("fare_amount") > float(fare_cfg["max_inclusive"])),
        "passenger_count_null": pl.col("passenger_count").is_null(),
        "passenger_count_below_min": pl.col("passenger_count").is_not_null()
        & (pl.col("passenger_count") < float(pax_cfg["min_inclusive"])),
        "passenger_count_above_max": pl.col("passenger_count").is_not_null()
        & (pl.col("passenger_count") > float(pax_cfg["max_inclusive"])),
        "trip_distance_null": pl.col("trip_distance").is_null(),
        "trip_distance_non_positive": pl.col("trip_distance").is_not_null()
        & (pl.col("trip_distance") <= float(dist_cfg["min_exclusive"])),
        "trip_distance_above_max": pl.col("trip_distance").is_not_null()
        & (pl.col("trip_distance") > float(dist_cfg["max_inclusive"])),
        "pickup_or_dropoff_null": pl.col("tpep_pickup_datetime").is_null()
        | pl.col("tpep_dropoff_datetime").is_null(),
        "dropoff_not_after_pickup": pl.col("tpep_pickup_datetime").is_not_null()
        & pl.col("tpep_dropoff_datetime").is_not_null()
        & (pl.col("tpep_dropoff_datetime") <= pl.col("tpep_pickup_datetime")),
        "trip_duration_below_min": pl.col(target_col).is_null()
        | (pl.col(target_col) < float(target_cfg["min_minutes"])),
        "trip_duration_above_max": pl.col(target_col).is_not_null()
        & (pl.col(target_col) > float(target_cfg["max_minutes"])),
        "pu_location_invalid": pl.col("PULocationID").is_null()
        | (pl.col("PULocationID") < int(pu_cfg["min_inclusive"]))
        | (pl.col("PULocationID") > int(pu_cfg["max_inclusive"])),
        "do_location_invalid": pl.col("DOLocationID").is_null()
        | (pl.col("DOLocationID") < int(do_cfg["min_inclusive"]))
        | (pl.col("DOLocationID") > int(do_cfg["max_inclusive"])),
    }


def quarantine_dataframe(
    df: pl.DataFrame,
    contract: dict[str, Any] | None = None,
    year_month: str = "sample",
) -> QuarantineResult:
    """Validate records in Polars, isolate bad rows into quarantine, and verify curated rows with Pandera."""
    cfg = contract or load_data_contract()
    target_col = cfg["target"]["column"]
    prepared = prepare_with_duration(df, target_col=target_col)

    rule_exprs = _rule_violation_expressions(cfg)
    flag_cols = [f"__viol_{name}" for name in rule_exprs]
    flagged = prepared.with_columns(
        [expr.fill_null(True).alias(f"__viol_{name}") for name, expr in rule_exprs.items()]
    )

    any_violation_expr = pl.any_horizontal([pl.col(col) for col in flag_cols])
    flagged = flagged.with_columns(any_violation_expr.alias("__is_dirty"))

    # Compute exact per-rule violation counts in a single aggregation pass
    agg_exprs = [pl.len().alias("__total_rows"), pl.col("__is_dirty").sum().alias("__dirty_rows")]
    agg_exprs.extend(pl.col(f"__viol_{name}").sum().alias(name) for name in rule_exprs)
    counts_row = flagged.select(agg_exprs).to_dicts()[0]

    total_rows = int(counts_row["__total_rows"])
    dirty_rows = int(counts_row["__dirty_rows"])
    curated_rows = total_rows - dirty_rows

    rule_counts = {name: int(counts_row[name]) for name in rule_exprs}

    curated_df = flagged.filter(~pl.col("__is_dirty")).drop([*flag_cols, "__is_dirty"])

    # Annotate quarantined records with explicit violated rule names
    reason_exprs = [
        pl.when(pl.col(f"__viol_{name}")).then(pl.lit(name)).otherwise(pl.lit(None))
        for name in rule_exprs
    ]
    dirty_df = (
        flagged.filter(pl.col("__is_dirty"))
        .with_columns(pl.concat_str(reason_exprs, separator=",", ignore_nulls=True).alias("quarantine_reason"))
        .drop([*flag_cols, "__is_dirty"])
    )

    # Enforce Pandera contract gate on curated records
    if curated_df.height > 0:
        curated_df = validate_with_pandera(curated_df, cfg)

    # Diagnostic extremes observed in dirty data (proves non-silent capture of anomalies)
    anomalies_summary: dict[str, Any] = {}
    if dirty_df.height > 0:
        stats = dirty_df.select(
            pl.col("fare_amount").min().alias("min_fare_amount"),
            pl.col("fare_amount").max().alias("max_fare_amount"),
            pl.col("trip_distance").max().alias("max_trip_distance"),
            pl.col("passenger_count").min().alias("min_passenger_count"),
        ).to_dicts()[0]
        anomalies_summary = {
            k: (float(v) if v is not None else None) for k, v in stats.items()
        }

    report = {
        "year_month": year_month,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_rows": total_rows,
        "curated_rows": curated_rows,
        "quarantined_rows": dirty_rows,
        "quarantine_rate_pct": round((dirty_rows / total_rows) * 100.0, 4) if total_rows else 0.0,
        "rule_violation_counts": rule_counts,
        "missing_passenger_total": rule_counts["passenger_count_null"] + rule_counts["passenger_count_below_min"],
        "observed_dirty_extremes": anomalies_summary,
    }

    return QuarantineResult(curated_df=curated_df, dirty_df=dirty_df, report=report)


@task(name="download_nyc_tlc_parquet", retries=2, retry_delay_seconds=5)
def download_month_parquet(year_month: str, contract: dict[str, Any] | None = None) -> Path:
    """Download a monthly NYC TLC Yellow Taxi Parquet file if not already cached in `data/raw/`."""
    cfg = contract or load_data_contract()
    raw_dir = resolve_project_path(cfg["paths"]["raw_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)

    target_path = raw_dir / f"yellow_tripdata_{year_month}.parquet"
    if target_path.exists() and target_path.stat().st_size > 0:
        logger.info("Using cached raw parquet: %s", target_path)
        return target_path

    url = cfg["dataset"]["url_template"].format(year_month=year_month)
    part_path = raw_dir / f"yellow_tripdata_{year_month}.parquet.part"
    logger.info("Downloading %s -> %s", url, target_path)

    with httpx.stream("GET", url, follow_redirects=True, timeout=180.0) as response:
        response.raise_for_status()
        with part_path.open("wb") as out_fh:
            for chunk in response.iter_bytes(chunk_size=1024 * 1024):
                out_fh.write(chunk)

    part_path.replace(target_path)
    logger.info("Downloaded %s (%.2f MB)", target_path.name, target_path.stat().st_size / (1024 * 1024))
    return target_path


@task(name="validate_and_quarantine_month")
def validate_and_quarantine_month(
    raw_path: Path,
    year_month: str,
    contract: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Read raw Parquet with Polars, apply Pandera + contract quarantine, and persist outputs."""
    cfg = contract or load_data_contract()
    curated_dir = resolve_project_path(cfg["paths"]["curated_dir"])
    quarantine_dir = resolve_project_path(cfg["paths"]["quarantine_dir"])
    curated_dir.mkdir(parents=True, exist_ok=True)
    quarantine_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Reading raw parquet with Polars: %s", raw_path)
    raw_df = pl.read_parquet(raw_path)
    result = quarantine_dataframe(raw_df, contract=cfg, year_month=year_month)

    curated_path = curated_dir / f"yellow_tripdata_{year_month}.parquet"
    dirty_path = quarantine_dir / f"dirty_{year_month}.parquet"
    report_path = quarantine_dir / f"report_{year_month}.json"

    result.curated_df.write_parquet(curated_path, compression="zstd")
    result.dirty_df.write_parquet(dirty_path, compression="zstd")
    with report_path.open("w", encoding="utf-8") as fh:
        json.dump(result.report, fh, indent=2)

    logger.info(
        "Month %s -> curated=%d, quarantined=%d (%.2f%%). Report: %s",
        year_month,
        result.report["curated_rows"],
        result.report["quarantined_rows"],
        result.report["quarantine_rate_pct"],
        report_path,
    )
    return result.report


@flow(name="nyc-tlc-ingest-validate")
def ingest_validate_flow(months: list[str] | None = None) -> list[dict[str, Any]]:
    """Prefect flow orchestrating download, Polars validation, and quarantine per month."""
    cfg = load_data_contract()
    target_months = months or list(cfg["dataset"]["default_months"])
    reports: list[dict[str, Any]] = []
    for ym in target_months:
        raw_path = download_month_parquet(ym, cfg)
        report = validate_and_quarantine_month(raw_path, ym, cfg)
        reports.append(report)
    return reports


def main() -> None:
    """CLI entrypoint for Phase 1 ingestion and quarantine."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = argparse.ArgumentParser(description="Ingest & validate NYC TLC Yellow Taxi Parquet files.")
    parser.add_argument(
        "--months",
        nargs="+",
        default=None,
        help="Months in YYYY-MM format (defaults to config/data_contract.yaml default_months).",
    )
    args = parser.parse_args()
    reports = ingest_validate_flow(args.months)
    print(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
