"""Phase 3: Champion vs Challenger automated promotion gate backed by MLflow 3 aliases."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from typing import Any

import mlflow
import mlflow.lightgbm
import numpy as np
from mlflow.exceptions import MlflowException

from src.config import load_data_contract, load_model_config
from src.training.train import (
    NaiveBaseline,
    compute_regression_metrics,
    load_temporal_split,
    prepare_model_matrix,
    resolve_mlflow_tracking_uri,
)

logger = logging.getLogger(__name__)


def _load_model_by_alias(model_name: str, alias: str) -> tuple[Any, str] | tuple[None, None]:
    """Load an MLflow registered model by alias if it exists."""
    client = mlflow.tracking.MlflowClient()
    try:
        mv = client.get_model_version_by_alias(model_name, alias)
    except MlflowException:
        return None, None
    model_uri = f"models:/{model_name}@{alias}"
    loaded = mlflow.lightgbm.load_model(model_uri)
    return loaded, str(mv.version)


def evaluate_and_promote(
    challenger_alias: str | None = None,
    champion_alias: str | None = None,
) -> dict[str, Any]:
    """Compare latest Challenger against NaiveBaseline and current @champion on temporal hold-out."""
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    mdl_cfg = load_model_config()
    d_cfg = load_data_contract()

    mlflow.set_tracking_uri(resolve_mlflow_tracking_uri(mdl_cfg))
    reg_name = mdl_cfg["mlflow"]["registered_model_name"]
    c_alias = challenger_alias or mdl_cfg["mlflow"]["challenger_alias"]
    champ_alias = champion_alias or mdl_cfg["mlflow"]["champion_alias"]
    gate_cfg = mdl_cfg["evaluation_gate"]

    client = mlflow.tracking.MlflowClient()
    challenger_model, challenger_version = _load_model_by_alias(reg_name, c_alias)
    if challenger_model is None or challenger_version is None:
        versions = client.search_model_versions(f"name='{reg_name}'")
        if not versions:
            raise RuntimeError(f"No model versions registered under '{reg_name}'. Run train.py first.")
        latest_v = max(versions, key=lambda v: int(v.version))
        challenger_version = str(latest_v.version)
        challenger_model = mlflow.lightgbm.load_model(f"models:/{reg_name}/{challenger_version}")

    _, val_df = load_temporal_split(mdl_cfg, d_cfg)
    feature_cols = list(mdl_cfg["features"]["feature_columns"])
    cat_cols = list(mdl_cfg["features"]["categorical_columns"])
    target_col = d_cfg["target"]["column"]

    X_val = prepare_model_matrix(val_df, feature_cols, cat_cols)
    y_val = val_df[target_col].to_numpy().astype(np.float64)

    challenger_preds = np.clip(challenger_model.predict(X_val), 1.0, 180.0)
    challenger_metrics = compute_regression_metrics(y_val, challenger_preds)

    naive = NaiveBaseline(speed_mph=float(mdl_cfg["baseline"]["naive_speed_mph"]))
    naive_preds = naive.predict(val_df)
    naive_metrics = compute_regression_metrics(y_val, naive_preds)

    champion_model, champion_version = _load_model_by_alias(reg_name, champ_alias)
    champion_metrics: dict[str, float] | None = None
    if champion_model is not None and champion_version != challenger_version:
        champion_preds = np.clip(champion_model.predict(X_val), 1.0, 180.0)
        champion_metrics = compute_regression_metrics(y_val, champion_preds)

    min_r2 = float(gate_cfg["min_r2"])
    beats_r2 = challenger_metrics["r2"] >= min_r2
    beats_naive = (
        challenger_metrics["mae"] < naive_metrics["mae"]
        and challenger_metrics["rmse"] < naive_metrics["rmse"]
    )
    if champion_metrics is not None and gate_cfg.get("require_beat_champion_mae", True):
        beats_champion = challenger_metrics["mae"] <= champion_metrics["mae"]
    else:
        beats_champion = True

    promoted = bool(beats_r2 and beats_naive and beats_champion)
    if promoted:
        client.set_registered_model_alias(reg_name, champ_alias, challenger_version)
        logger.info(
            "PROMOTED version %s to @%s (R2=%.4f, MAE=%.4f, RMSE=%.4f)",
            challenger_version,
            champ_alias,
            challenger_metrics["r2"],
            challenger_metrics["mae"],
            challenger_metrics["rmse"],
        )
    else:
        logger.error(
            "GATE FAILED for version %s: beats_r2=%s (R2=%.4f >= %.4f), "
            "beats_naive=%s (MAE=%.4f < %.4f), beats_champion=%s",
            challenger_version,
            beats_r2,
            challenger_metrics["r2"],
            min_r2,
            beats_naive,
            challenger_metrics["mae"],
            naive_metrics["mae"],
            beats_champion,
        )

    return {
        "promoted": promoted,
        "challenger_version": challenger_version,
        "champion_version_before": champion_version,
        "challenger_metrics": challenger_metrics,
        "naive_metrics": naive_metrics,
        "champion_metrics": champion_metrics,
        "checks": {
            "beats_r2": beats_r2,
            "beats_naive": beats_naive,
            "beats_champion": beats_champion,
        },
    }


def main() -> None:
    """CLI entrypoint for Phase 3 Champion-Challenger evaluation gate."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = argparse.ArgumentParser(description="Evaluate Challenger vs Naive & Champion model.")
    parser.add_argument("--challenger-alias", default=None)
    parser.add_argument("--champion-alias", default=None)
    args = parser.parse_args()

    result = evaluate_and_promote(args.challenger_alias, args.champion_alias)
    print(json.dumps(result, indent=2))
    if not result["promoted"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
