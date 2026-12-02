"""Phase 3: Strict temporal-split LightGBM training & MLflow 3 Model Registry tracking."""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Any

import lightgbm as lgb
import matplotlib
import mlflow
import mlflow.lightgbm
import numpy as np
import polars as pl
from mlflow.models import infer_signature
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

from src.config import load_data_contract, load_model_config, resolve_project_path
from src.pipelines.feature_builder import assert_no_leakage_columns

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

logger = logging.getLogger(__name__)


class NaiveBaseline:
    """Naive speed-based baseline model: duration = (trip_distance / speed_mph) * 60."""

    def __init__(self, speed_mph: float = 14.0) -> None:
        if speed_mph <= 0:
            raise ValueError("speed_mph must be positive")
        self.speed_mph = float(speed_mph)

    def predict(self, df_or_dist: pl.DataFrame | np.ndarray | Any) -> np.ndarray:
        """Predict trip duration in minutes from trip_distance."""
        if isinstance(df_or_dist, pl.DataFrame):
            dist = df_or_dist["trip_distance"].to_numpy()
        elif hasattr(df_or_dist, "__getitem__") and not isinstance(df_or_dist, np.ndarray):
            dist = np.asarray(df_or_dist["trip_distance"], dtype=np.float64)
        else:
            dist = np.asarray(df_or_dist, dtype=np.float64)
        return (dist / self.speed_mph) * 60.0


def resolve_mlflow_tracking_uri(model_cfg: dict[str, Any] | None = None) -> str:
    """Resolve MLflow tracking URI from env or local SQLite store inside project root."""
    env_uri = os.environ.get("MLFLOW_TRACKING_URI")
    if env_uri:
        return env_uri
    cfg = model_cfg or load_model_config()
    default_uri = str(cfg["mlflow"]["default_tracking_uri"])
    if default_uri == "sqlite:///mlflow.db":
        db_path = resolve_project_path("mlflow.db")
        return f"sqlite:///{db_path.as_posix()}"
    return default_uri


def load_temporal_split(
    model_cfg: dict[str, Any] | None = None,
    data_cfg: dict[str, Any] | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Load `features_{train_month}.parquet` with Polars and perform strict temporal splitting."""
    mdl = model_cfg or load_model_config()
    d_cfg = data_cfg or load_data_contract()

    split_cfg = mdl["data_split"]
    train_month = split_cfg["train_month"]
    curated_dir = resolve_project_path(d_cfg["paths"]["curated_dir"])
    feat_path = curated_dir / f"features_{train_month}.parquet"
    if not feat_path.exists():
        raise FileNotFoundError(
            f"Feature file not found: {feat_path}. Run `python -m src.pipelines.feature_builder` first."
        )

    lf = pl.scan_parquet(feat_path)
    train_start = pl.lit(f"{train_month}-01 00:00:00").str.to_datetime("%Y-%m-%d %H:%M:%S")
    train_end = pl.lit(split_cfg["train_end_exclusive"]).str.to_datetime("%Y-%m-%d %H:%M:%S")
    val_start = pl.lit(split_cfg["val_start_inclusive"]).str.to_datetime("%Y-%m-%d %H:%M:%S")
    val_end = pl.lit(split_cfg["val_end_exclusive"]).str.to_datetime("%Y-%m-%d %H:%M:%S")

    train_df = lf.filter(
        (pl.col("tpep_pickup_datetime") >= train_start)
        & (pl.col("tpep_pickup_datetime") < train_end)
    ).collect()

    val_df = lf.filter(
        (pl.col("tpep_pickup_datetime") >= val_start)
        & (pl.col("tpep_pickup_datetime") < val_end)
    ).collect()

    if train_df.height == 0 or val_df.height == 0:
        raise RuntimeError(
            f"Empty temporal split! train_rows={train_df.height}, val_rows={val_df.height}"
        )

    # Assert strict chronological ordering with zero overlap
    max_train_ts = train_df["tpep_pickup_datetime"].max()
    min_val_ts = val_df["tpep_pickup_datetime"].min()
    if max_train_ts >= min_val_ts:
        raise AssertionError(
            f"Temporal split overlap detected: max_train_ts={max_train_ts} >= min_val_ts={min_val_ts}"
        )

    return train_df, val_df


def prepare_model_matrix(
    df: pl.DataFrame,
    feature_columns: list[str],
    categorical_columns: list[str],
) -> Any:
    """Extract validated feature columns from Polars into a LightGBM-ready DataFrame."""
    assert_no_leakage_columns(feature_columns)
    X_pd = df.select(feature_columns).to_pandas()
    for col in X_pd.columns:
        if col in categorical_columns:
            X_pd[col] = X_pd[col].astype("int32")
        else:
            X_pd[col] = X_pd[col].astype("float64")
    return X_pd


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute RMSE, MAE, and R2 regression metrics."""
    return {
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def build_monotone_constraints(feature_columns: list[str]) -> list[int]:
    """Enforce non-decreasing predictions with trip distance and expected route/zone durations."""
    monotonic_positive = {
        "trip_distance",
        "expected_duration_route_min",
        "expected_duration_pu_hour_min",
    }
    return [1 if col in monotonic_positive else 0 for col in feature_columns]


def _save_feature_importance_plot(
    model: lgb.LGBMRegressor,
    feature_columns: list[str],
    output_path: Path,
) -> None:
    """Save horizontal bar chart of LightGBM gain feature importances."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    importances = model.booster_.feature_importance(importance_type="gain")
    order = np.argsort(importances)
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(np.array(feature_columns)[order], importances[order], color="#1f77b4")
    ax.set_title("LightGBM Feature Importance (Gain)")
    ax.set_xlabel("Total Split Gain")
    plt.tight_layout()
    fig.savefig(output_path, dpi=140)
    plt.close(fig)


def train_and_register(
    max_train_rows: int | None = None,
    max_val_rows: int | None = None,
) -> dict[str, Any]:
    """Train LightGBM on strict temporal split, evaluate against NaiveBaseline, and log to MLflow 3."""
    mdl_cfg = load_model_config()
    d_cfg = load_data_contract()

    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    tracking_uri = resolve_mlflow_tracking_uri(mdl_cfg)
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(mdl_cfg["mlflow"]["experiment_name"])

    train_df, val_df = load_temporal_split(mdl_cfg, d_cfg)
    if max_train_rows and train_df.height > max_train_rows:
        train_df = train_df.tail(max_train_rows)
    if max_val_rows and val_df.height > max_val_rows:
        val_df = val_df.head(max_val_rows)

    feature_cols = list(mdl_cfg["features"]["feature_columns"])
    cat_cols = list(mdl_cfg["features"]["categorical_columns"])
    target_col = d_cfg["target"]["column"]

    logger.info(
        "Preparing training matrix: train_rows=%d, val_rows=%d, features=%d",
        train_df.height,
        val_df.height,
        len(feature_cols),
    )

    X_train = prepare_model_matrix(train_df, feature_cols, cat_cols)
    y_train = train_df[target_col].to_numpy().astype(np.float64)
    X_val = prepare_model_matrix(val_df, feature_cols, cat_cols)
    y_val = val_df[target_col].to_numpy().astype(np.float64)

    # Naive Baseline evaluation
    naive = NaiveBaseline(speed_mph=float(mdl_cfg["baseline"]["naive_speed_mph"]))
    naive_preds = naive.predict(val_df)
    naive_metrics = compute_regression_metrics(y_val, naive_preds)

    # LightGBM Challenger training
    lgb_params = dict(mdl_cfg["lightgbm"])
    lgb_params["monotone_constraints"] = build_monotone_constraints(feature_cols)

    model = lgb.LGBMRegressor(**lgb_params)
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        categorical_feature=[c for c in cat_cols if c in feature_cols],
        callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
    )

    val_preds = np.clip(model.predict(X_val), 1.0, 180.0)
    val_metrics = compute_regression_metrics(y_val, val_preds)

    reports_dir = resolve_project_path(mdl_cfg["monitoring"]["reports_dir"])
    fi_path = reports_dir / "feature_importance.png"
    _save_feature_importance_plot(model, feature_cols, fi_path)

    reg_model_name = mdl_cfg["mlflow"]["registered_model_name"]
    challenger_alias = mdl_cfg["mlflow"]["challenger_alias"]

    with mlflow.start_run(run_name="lightgbm-temporal-split") as run:
        mlflow.log_params(
            {
                **{k: v for k, v in lgb_params.items() if k != "monotone_constraints"},
                "train_rows": train_df.height,
                "val_rows": val_df.height,
                "best_iteration": int(model.best_iteration_ or lgb_params["n_estimators"]),
                "train_end_exclusive": mdl_cfg["data_split"]["train_end_exclusive"],
                "val_start_inclusive": mdl_cfg["data_split"]["val_start_inclusive"],
            }
        )
        mlflow.log_metrics(
            {
                "val_rmse": val_metrics["rmse"],
                "val_mae": val_metrics["mae"],
                "val_r2": val_metrics["r2"],
                "naive_rmse": naive_metrics["rmse"],
                "naive_mae": naive_metrics["mae"],
                "naive_r2": naive_metrics["r2"],
            }
        )
        mlflow.log_artifact(str(fi_path))

        input_example = X_val.head(5)
        signature = infer_signature(input_example, val_preds[:5])
        model_info = mlflow.lightgbm.log_model(
            lgb_model=model,
            name="model",
            registered_model_name=reg_model_name,
            signature=signature,
            input_example=input_example,
        )

        client = mlflow.tracking.MlflowClient()
        version = getattr(model_info, "registered_model_version", None)
        if version is None:
            versions = client.search_model_versions(f"name='{reg_model_name}'")
            version = str(max(int(v.version) for v in versions))
        else:
            version = str(version)

        client.set_registered_model_alias(reg_model_name, challenger_alias, version)
        run_id = run.info.run_id

    summary = {
        "tracking_uri": tracking_uri,
        "run_id": run_id,
        "registered_model_name": reg_model_name,
        "challenger_version": version,
        "val_metrics": val_metrics,
        "naive_metrics": naive_metrics,
    }
    logger.info("Training complete: %s", json.dumps(summary, indent=2))
    return summary


def main() -> None:
    """CLI entrypoint for Phase 3 model training."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = argparse.ArgumentParser(description="Train LightGBM NYC Taxi ETA model with MLflow 3.")
    parser.add_argument("--max-train-rows", type=int, default=None)
    parser.add_argument("--max-val-rows", type=int, default=None)
    args = parser.parse_args()
    summary = train_and_register(
        max_train_rows=args.max_train_rows,
        max_val_rows=args.max_val_rows,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
