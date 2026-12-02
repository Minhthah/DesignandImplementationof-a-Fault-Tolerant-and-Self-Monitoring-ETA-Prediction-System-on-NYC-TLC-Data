"""Phase 6: Post-deployment monitoring under delayed labels with Evidently AI + NannyML DLE."""

from __future__ import annotations

import argparse
import json
import logging
import os
from datetime import timedelta
from pathlib import Path
from typing import Any

import matplotlib
import nannyml as nml
import numpy as np
import pandas as pd
import polars as pl
from evidently import Dataset, DataDefinition, Report
from evidently.presets import DataDriftPreset
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from src.config import load_data_contract, load_model_config, resolve_project_path
from src.serving.server import load_champion_model
from src.training.train import prepare_model_matrix

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

logger = logging.getLogger(__name__)

NANNYML_LIMITATION_NOTE = (
    "NannyML Direct Loss Estimation (DLE) estimates MAE/RMSE under the assumption that "
    "P(Y|X) remains invariant and performance shifts originate from covariate shift P(X). "
    "For pure Concept Drift where P(Y|X) changes while P(X) stays stationary (for example, "
    "a sudden city-wide 20 mph speed limit across Manhattan), delayed ground-truth "
    "reconciliation once labels arrive remains mandatory."
)


def _sample_chronologically_per_day(
    lf: pl.LazyFrame,
    start_ts: str,
    end_ts: str,
    target_total_rows: int,
    seed: int = 42,
) -> pl.DataFrame:
    """Filter strictly within [start_ts, end_ts) and sample uniformly per day using Polars."""
    start_expr = pl.lit(start_ts).str.to_datetime("%Y-%m-%d %H:%M:%S")
    end_expr = pl.lit(end_ts).str.to_datetime("%Y-%m-%d %H:%M:%S")

    filtered = (
        lf.filter(
            (pl.col("tpep_pickup_datetime") >= start_expr)
            & (pl.col("tpep_pickup_datetime") < end_expr)
        )
        .with_columns(pl.col("tpep_pickup_datetime").dt.date().alias("__day"))
        .collect()
    )
    if filtered.height == 0:
        return filtered.drop("__day")

    n_days = max(1, filtered["__day"].n_unique())
    per_day = max(200, target_total_rows // n_days)

    sampled_parts: list[pl.DataFrame] = []
    for (_,), day_df in filtered.partition_by("__day", as_dict=True).items():
        if day_df.height > per_day:
            sampled_parts.append(day_df.sample(n=per_day, seed=seed))
        else:
            sampled_parts.append(day_df)

    combined = pl.concat(sampled_parts).drop("__day").sort("tpep_pickup_datetime")
    return combined


def _extract_evidently_drift_summary(report_dict: dict[str, Any]) -> dict[str, Any]:
    """Parse Evidently 0.7 Snapshot.dict() output into drifted column summary."""
    drifted_columns: list[str] = []
    column_pvalues: dict[str, float] = {}
    drift_share = 0.0
    n_drifted = 0
    n_total = 0

    for metric_entry in report_dict.get("metrics", []):
        value = metric_entry.get("value")
        metric_name = str(metric_entry.get("metric_name", ""))
        config = metric_entry.get("config", {})
        if isinstance(value, dict) and "share" in value and "count" in value:
            n_drifted = int(value["count"])
            drift_share = float(value["share"])
        elif "ValueDrift" in metric_name and "column" in config:
            col = str(config["column"])
            n_total += 1
            if isinstance(value, (int, float)):
                column_pvalues[col] = float(value)
                threshold = float(config.get("threshold", 0.05))
                # Evidently ValueDrift value may be p-value or Wasserstein/distance depending on method
                method = str(config.get("method", "")).lower()
                is_drifted = (
                    float(value) < threshold
                    if ("ks" in method or "chi" in method or "z" in method or "p_value" in method)
                    else float(value) >= threshold
                )
                if is_drifted:
                    drifted_columns.append(col)

    if n_total > 0 and n_drifted == 0 and drifted_columns:
        n_drifted = len(drifted_columns)
        drift_share = round(n_drifted / n_total, 4)

    return {
        "n_columns_evaluated": n_total,
        "n_drifted_columns": n_drifted,
        "drift_share": round(drift_share, 4),
        "drifted_columns": drifted_columns,
        "column_scores": column_pvalues,
    }


def _plot_dle_vs_realized(
    daily_df: pd.DataFrame,
    baseline_mae: float,
    alert_threshold_mae: float,
    delay_start_dt: pd.Timestamp,
    output_path: Path,
) -> None:
    """Plot NannyML DLE estimated MAE & RMSE vs realized ground-truth performance."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dates = pd.to_datetime(daily_df["date"])

    fig, axes = plt.subplots(2, 1, figsize=(13, 8.5), sharex=True)

    # Top subplot: MAE
    ax = axes[0]
    ax.plot(dates, daily_df["dle_estimated_mae"], label="NannyML DLE Estimated MAE", color="#1f77b4", linewidth=2.0)
    if "dle_mae_upper_cb" in daily_df and "dle_mae_lower_cb" in daily_df:
        ax.fill_between(
            dates,
            daily_df["dle_mae_lower_cb"],
            daily_df["dle_mae_upper_cb"],
            color="#1f77b4",
            alpha=0.15,
            label="DLE ±3 SE Band",
        )
    ax.plot(
        dates,
        daily_df["realized_mae_unlocked"],
        label="Realized MAE (Unlocked Ground Truth)",
        color="#d62728",
        linestyle="--",
        linewidth=1.8,
    )
    ax.axhline(baseline_mae, color="#2ca02c", linestyle=":", linewidth=1.4, label=f"Ref Baseline MAE ({baseline_mae:.2f}m)")
    ax.axhline(
        alert_threshold_mae,
        color="#ff7f0e",
        linestyle="-.",
        linewidth=1.5,
        label=f"Retrain Trigger (+20%: {alert_threshold_mae:.2f}m)",
    )
    ax.axvspan(delay_start_dt, dates.max(), color="#ff7f0e", alpha=0.12, label="7-Day Delayed Label Window (NaN)")
    ax.set_ylabel("MAE (minutes)")
    ax.set_title("Delayed-Label Monitoring: NannyML DLE Estimated MAE vs Unlocked Realized MAE (Feb–Mar 2024)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=8, ncol=2)

    # Bottom subplot: RMSE
    ax2 = axes[1]
    ax2.plot(dates, daily_df["dle_estimated_rmse"], label="NannyML DLE Estimated RMSE", color="#9467bd", linewidth=2.0)
    ax2.plot(
        dates,
        daily_df["realized_rmse_unlocked"],
        label="Realized RMSE (Unlocked Ground Truth)",
        color="#8c564b",
        linestyle="--",
        linewidth=1.8,
    )
    ax2.axvspan(delay_start_dt, dates.max(), color="#ff7f0e", alpha=0.12, label="7-Day Delayed Label Window (NaN)")
    ax2.set_ylabel("RMSE (minutes)")
    ax2.set_xlabel("Pickup Date (UTC)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper left", fontsize=8)
    ax2.xaxis.set_major_locator(mdates.WeekdayLocator(interval=1))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    plt.xticks(rotation=30)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def run_drift_monitoring() -> dict[str, Any]:
    """Execute Phase 6 monitoring with Evidently AI + NannyML DLE under simulated 7-day delayed labels."""
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    mdl_cfg = load_model_config()
    d_cfg = load_data_contract()
    mon_cfg = mdl_cfg["monitoring"]
    split_cfg = mdl_cfg["data_split"]

    curated_dir = resolve_project_path(d_cfg["paths"]["curated_dir"])
    reports_dir = resolve_project_path(mon_cfg["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    ref_month = mon_cfg["reference_month"]
    analysis_months = list(mon_cfg["analysis_months"])
    ref_path = curated_dir / f"features_{ref_month}.parquet"
    if not ref_path.exists():
        raise FileNotFoundError(f"Reference features missing: {ref_path}")

    seed = int(mdl_cfg["project"]["random_state"])
    ref_pl = _sample_chronologically_per_day(
        pl.scan_parquet(ref_path),
        start_ts=split_cfg["val_start_inclusive"],
        end_ts=split_cfg["val_end_exclusive"],
        target_total_rows=int(mon_cfg["sample_size_reference"]),
        seed=seed,
    )

    analysis_parts: list[pl.DataFrame] = []
    per_month_target = max(10000, int(mon_cfg["sample_size_analysis"]) // len(analysis_months))
    for ym in analysis_months:
        p = curated_dir / f"features_{ym}.parquet"
        if not p.exists():
            raise FileNotFoundError(f"Analysis features missing: {p}")
        year, month = map(int, ym.split("-"))
        next_year, next_month = (year + 1, 1) if month == 12 else (year, month + 1)
        start_str = f"{year:04d}-{month:02d}-01 00:00:00"
        end_str = f"{next_year:04d}-{next_month:02d}-01 00:00:00"
        analysis_parts.append(
            _sample_chronologically_per_day(
                pl.scan_parquet(p),
                start_ts=start_str,
                end_ts=end_str,
                target_total_rows=per_month_target,
                seed=seed,
            )
        )
    analysis_pl = pl.concat(analysis_parts).sort("tpep_pickup_datetime")

    # Score both reference and analysis datasets with champion model
    model, model_version = load_champion_model(mdl_cfg)
    feature_cols = list(mdl_cfg["features"]["feature_columns"])
    cat_cols = list(mdl_cfg["features"]["categorical_columns"])
    target_col = d_cfg["target"]["column"]

    X_ref_lgb = prepare_model_matrix(ref_pl, feature_cols, cat_cols)
    X_ana_lgb = prepare_model_matrix(analysis_pl, feature_cols, cat_cols)

    ref_preds = np.clip(model.predict(X_ref_lgb), 1.0, 180.0)
    ana_preds = np.clip(model.predict(X_ana_lgb), 1.0, 180.0)

    # Convert to clean numeric/pandas DataFrames at the NannyML/Evidently boundary
    ref_pd = ref_pl.select(["tpep_pickup_datetime", target_col, *feature_cols]).to_pandas()
    ref_pd["y_pred"] = ref_preds

    analysis_unlocked_pd = analysis_pl.select(["tpep_pickup_datetime", target_col, *feature_cols]).to_pandas()
    analysis_unlocked_pd["y_pred"] = ana_preds

    # Simulate delayed labels: hide last 7 days of ground truth
    hidden_days = int(mon_cfg["hidden_label_days"])
    max_ts = pd.to_datetime(analysis_unlocked_pd["tpep_pickup_datetime"]).max()
    delay_cutoff = max_ts - timedelta(days=hidden_days)

    analysis_delayed_pd = analysis_unlocked_pd.copy()
    delayed_mask = pd.to_datetime(analysis_delayed_pd["tpep_pickup_datetime"]) >= delay_cutoff
    analysis_delayed_pd.loc[delayed_mask, target_col] = np.nan

    logger.info(
        "Running NannyML DLE (reference=%d, analysis=%d, delayed_label_rows=%d)",
        len(ref_pd),
        len(analysis_delayed_pd),
        int(delayed_mask.sum()),
    )

    # Fit NannyML DLE on reference and estimate on delayed-label production data
    dle_features = [c for c in feature_cols if c != "VendorID"]
    estimator = nml.DLE(
        feature_column_names=dle_features,
        y_pred="y_pred",
        y_true=target_col,
        timestamp_column_name="tpep_pickup_datetime",
        chunk_period=str(mon_cfg["chunk_period"]),
        metrics=["mae", "rmse"],
        hyperparameters={"n_estimators": 100, "learning_rate": 0.05, "random_state": seed, "verbose": -1},
    )
    estimator.fit(ref_pd)
    dle_results = estimator.estimate(analysis_delayed_pd)
    dle_analysis_df = dle_results.filter(period="analysis").to_df()

    # Compute ground-truth daily realized MAE/RMSE from unlocked dataset for verification chart
    unlocked_daily = (
        analysis_unlocked_pd.assign(date=pd.to_datetime(analysis_unlocked_pd["tpep_pickup_datetime"]).dt.floor("D"))
        .groupby("date", as_index=False)
        .apply(
            lambda g: pd.Series(
                {
                    "realized_mae_unlocked": float(mean_absolute_error(g[target_col], g["y_pred"])),
                    "realized_rmse_unlocked": float(root_mean_squared_error(g[target_col], g["y_pred"])),
                    "row_count": int(len(g)),
                }
            ),
            include_groups=False,
        )
    )

    dle_summary_rows = pd.DataFrame(
        {
            "date": pd.to_datetime(dle_analysis_df[("chunk", "start_date")]).dt.floor("D"),
            "dle_estimated_mae": dle_analysis_df[("mae", "value")].astype(float).values,
            "dle_mae_lower_cb": dle_analysis_df[("mae", "lower_confidence_boundary")].astype(float).values,
            "dle_mae_upper_cb": dle_analysis_df[("mae", "upper_confidence_boundary")].astype(float).values,
            "dle_realized_mae_masked": dle_analysis_df[("mae", "realized")].astype(float).values,
            "dle_estimated_rmse": dle_analysis_df[("rmse", "value")].astype(float).values,
        }
    )

    daily_merged = pd.merge(dle_summary_rows, unlocked_daily, on="date", how="inner").sort_values("date")

    baseline_mae = float(mean_absolute_error(ref_pd[target_col], ref_pd["y_pred"]))
    baseline_rmse = float(root_mean_squared_error(ref_pd[target_col], ref_pd["y_pred"]))
    alert_ratio = float(mon_cfg["mae_degradation_alert_ratio"])
    alert_threshold_mae = baseline_mae * (1.0 + alert_ratio)

    max_estimated_mae = float(daily_merged["dle_estimated_mae"].max())
    mean_estimated_mae = float(daily_merged["dle_estimated_mae"].mean())
    trigger_retraining = bool(max_estimated_mae > alert_threshold_mae)

    # Evidently AI Data Drift Report on key features P(X) + y_pred
    evidently_cols = [
        "trip_distance",
        "PULocationID",
        "DOLocationID",
        "pickup_hour",
        "pickup_dayofweek",
        "route_rolling_7d_speed_mph",
        "y_pred",
    ]
    data_def = DataDefinition(
        numerical_columns=["trip_distance", "pickup_hour", "pickup_dayofweek", "route_rolling_7d_speed_mph", "y_pred"],
        categorical_columns=["PULocationID", "DOLocationID"],
    )
    ev_ref = Dataset.from_pandas(ref_pd[evidently_cols], data_definition=data_def)
    ev_cur = Dataset.from_pandas(analysis_delayed_pd[evidently_cols], data_definition=data_def)

    report = Report([DataDriftPreset()])
    snapshot = report.run(ev_cur, ev_ref)
    html_path = reports_dir / "evidently_drift_report.html"
    snapshot.save_html(str(html_path))
    evidently_summary = _extract_evidently_drift_summary(snapshot.dict())

    chart_path = reports_dir / "dle_vs_realized_mae.png"
    _plot_dle_vs_realized(
        daily_df=daily_merged,
        baseline_mae=baseline_mae,
        alert_threshold_mae=alert_threshold_mae,
        delay_start_dt=pd.Timestamp(delay_cutoff).floor("D"),
        output_path=chart_path,
    )

    summary_payload = {
        "model_version": model_version,
        "reference_rows": int(len(ref_pd)),
        "analysis_rows": int(len(analysis_delayed_pd)),
        "hidden_label_days": hidden_days,
        "masked_label_rows": int(delayed_mask.sum()),
        "baseline_reference_mae": round(baseline_mae, 4),
        "baseline_reference_rmse": round(baseline_rmse, 4),
        "alert_threshold_mae": round(alert_threshold_mae, 4),
        "max_dle_estimated_mae": round(max_estimated_mae, 4),
        "mean_dle_estimated_mae": round(mean_estimated_mae, 4),
        "mean_realized_mae_unlocked": round(float(daily_merged["realized_mae_unlocked"].mean()), 4),
        "TRIGGER_RETRAINING": trigger_retraining,
        "evidently_drift": evidently_summary,
        "artifacts": {
            "evidently_html": str(html_path),
            "dle_comparison_png": str(chart_path),
        },
        "nannyml_limitation_note": NANNYML_LIMITATION_NOTE,
    }

    summary_json_path = reports_dir / "drift_summary.json"
    with summary_json_path.open("w", encoding="utf-8") as fh:
        json.dump(summary_payload, fh, indent=2)

    logger.info(
        "Monitoring complete -> TRIGGER_RETRAINING=%s (baseline_mae=%.3f, max_est_mae=%.3f, threshold=%.3f)",
        trigger_retraining,
        baseline_mae,
        max_estimated_mae,
        alert_threshold_mae,
    )
    return summary_payload


def main() -> None:
    """CLI entrypoint for Phase 6 delayed-label drift monitoring."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = argparse.ArgumentParser(description="Run Evidently AI + NannyML DLE delayed-label monitoring.")
    parser.parse_args()
    summary = run_drift_monitoring()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
