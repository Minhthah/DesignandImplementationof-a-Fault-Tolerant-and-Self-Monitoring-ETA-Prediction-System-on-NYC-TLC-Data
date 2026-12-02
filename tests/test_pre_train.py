"""Phase 4 Pre-Train Tests: Overfit single 32-row batch, loss reduction, and reproducibility."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

from src.config import load_model_config
from src.training.train import build_monotone_constraints


def _make_synthetic_batch(n_rows: int = 32, seed: int = 42) -> tuple[pd.DataFrame, np.ndarray]:
    """Generate a deterministic feature batch matching `config/model_config.yaml`."""
    rng = np.random.default_rng(seed)
    cfg = load_model_config()
    feature_cols = list(cfg["features"]["feature_columns"])
    cat_cols = list(cfg["features"]["categorical_columns"])

    dist = rng.uniform(0.8, 18.0, size=n_rows)
    speed = rng.uniform(9.0, 26.0, size=n_rows)
    hour = rng.integers(0, 24, size=n_rows)
    dow = rng.integers(0, 7, size=n_rows)
    pu = rng.choice([132, 138, 161, 237, 142, 79], size=n_rows)
    do = rng.choice([161, 237, 142, 48, 230, 132], size=n_rows)

    exp_dur = np.clip((dist / speed) * 60.0, 1.0, 180.0)
    df = pd.DataFrame(
        {
            "trip_distance": dist,
            "passenger_count": rng.integers(1, 5, size=n_rows).astype(float),
            "pickup_hour": hour,
            "pickup_dayofweek": dow,
            "is_weekend": (dow >= 5).astype(int),
            "is_rush_hour": ((dow < 5) & (((hour >= 7) & (hour <= 9)) | ((hour >= 17) & (hour <= 19)))).astype(int),
            "is_airport_trip": (np.isin(pu, [132, 138]) | np.isin(do, [132, 138])).astype(int),
            "pickup_minute_of_day": hour * 60 + rng.integers(0, 60, size=n_rows),
            "PULocationID": pu,
            "DOLocationID": do,
            "RatecodeID": np.ones(n_rows, dtype=int),
            "VendorID": rng.choice([1, 2], size=n_rows),
            "route_rolling_7d_speed_mph": speed,
            "pu_hour_rolling_7d_speed_mph": speed * 0.98,
            "pu_rolling_7d_speed_mph": speed * 0.95,
            "do_rolling_7d_speed_mph": speed * 1.02,
            "route_trip_count_7d": rng.integers(5, 250, size=n_rows),
            "expected_duration_route_min": exp_dur,
            "expected_duration_pu_hour_min": np.clip(exp_dur * 1.02, 1.0, 180.0),
        }
    )[feature_cols]

    for col in df.columns:
        if col in cat_cols:
            df[col] = df[col].astype("int32")
        else:
            df[col] = df[col].astype("float64")

    y = np.clip(exp_dur + rng.normal(0.0, 1.2, size=n_rows), 1.0, 180.0)
    return df, y


def test_overfit_single_batch() -> None:
    """Model must memorize a single 32-row batch (`R2 > 0.95`) confirming gradient/split signal."""
    X, y = _make_synthetic_batch(n_rows=32, seed=42)
    cfg = load_model_config()
    feature_cols = list(cfg["features"]["feature_columns"])
    cat_cols = list(cfg["features"]["categorical_columns"])

    evals_result: dict = {}
    model = lgb.LGBMRegressor(
        n_estimators=250,
        learning_rate=0.1,
        num_leaves=31,
        min_child_samples=1,
        min_data_in_bin=1,
        monotone_constraints=build_monotone_constraints(feature_cols),
        random_state=42,
        verbose=-1,
    )
    model.fit(
        X,
        y,
        categorical_feature=cat_cols,
        eval_set=[(X, y)],
        eval_metric="rmse",
        callbacks=[lgb.record_evaluation(evals_result)],
    )

    preds = model.predict(X)
    r2 = r2_score(y, preds)
    rmse_curve = evals_result["training"]["rmse"]

    assert r2 > 0.95, f"Expected R2 > 0.95 on 32-row overfit test, got {r2:.4f}"
    assert rmse_curve[-1] < rmse_curve[0], "Training RMSE did not decrease after gradient boosting steps"


def test_reproducibility_with_fixed_random_state() -> None:
    """Two LightGBM models trained with identical random_state must produce identical predictions."""
    X, y = _make_synthetic_batch(n_rows=128, seed=7)
    cfg = load_model_config()
    feature_cols = list(cfg["features"]["feature_columns"])
    cat_cols = list(cfg["features"]["categorical_columns"])

    params = dict(cfg["lightgbm"])
    params["n_estimators"] = 40
    params["min_child_samples"] = 5
    params["monotone_constraints"] = build_monotone_constraints(feature_cols)

    m1 = lgb.LGBMRegressor(**params).fit(X, y, categorical_feature=cat_cols)
    m2 = lgb.LGBMRegressor(**params).fit(X, y, categorical_feature=cat_cols)

    p1 = m1.predict(X)
    p2 = m2.predict(X)
    assert np.allclose(p1, p2, atol=1e-12)
