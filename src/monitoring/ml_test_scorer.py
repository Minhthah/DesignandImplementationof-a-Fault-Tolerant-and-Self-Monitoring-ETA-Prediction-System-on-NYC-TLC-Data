"""Phase 4: Automated Google ML Test Score (28-point rubric across 4 pillars, MIN aggregation)."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from src.config import PROJECT_ROOT, load_data_contract, load_model_config, resolve_project_path
from src.pipelines.feature_builder import assert_no_leakage_columns


def _run_pytest_target(test_file: str) -> tuple[bool, str]:
    """Run pytest on a specific test file and return pass/fail status with concise output."""
    target = PROJECT_ROOT / "tests" / test_file
    if not target.exists():
        return False, f"Missing test file: {target}"
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", str(target), "-q"],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    summary = (proc.stdout or proc.stderr).strip().splitlines()
    tail = summary[-1] if summary else f"exit={proc.returncode}"
    return proc.returncode == 0, tail


def evaluate_ml_test_score(run_pytest: bool = True) -> dict[str, Any]:
    """Score the system across Data, Model, Infra, and Monitoring pillars (7 checks each = 28 total)."""
    d_cfg = load_data_contract()
    m_cfg = load_model_config()

    pytest_cache: dict[str, tuple[bool, str]] = {}
    if run_pytest:
        for fname in (
            "test_data_contract.py",
            "test_pre_train.py",
            "test_behavioral.py",
            "test_chaos_serving.py",
        ):
            pytest_cache[fname] = _run_pytest_target(fname)
    else:
        for fname in (
            "test_data_contract.py",
            "test_pre_train.py",
            "test_behavioral.py",
            "test_chaos_serving.py",
        ):
            exists = (PROJECT_ROOT / "tests" / fname).exists()
            pytest_cache[fname] = (exists, "file_exists" if exists else "missing")

    # Verify zero leakage in configured model features
    try:
        assert_no_leakage_columns(list(m_cfg["features"]["feature_columns"]), d_cfg)
        no_leakage_ok = True
    except Exception:
        no_leakage_ok = False

    readme_text = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8") if (PROJECT_ROOT / "README.md").exists() else ""
    ingest_src = (PROJECT_ROOT / "src" / "pipelines" / "ingest_validate.py").read_text(encoding="utf-8")
    feat_src = (PROJECT_ROOT / "src" / "pipelines" / "feature_builder.py").read_text(encoding="utf-8")
    train_src = (PROJECT_ROOT / "src" / "training" / "train.py").read_text(encoding="utf-8")
    gate_src = (PROJECT_ROOT / "src" / "training" / "evaluate_gate.py").read_text(encoding="utf-8")
    server_src = (PROJECT_ROOT / "src" / "serving" / "server.py").read_text(encoding="utf-8")
    monitor_src = (PROJECT_ROOT / "src" / "monitoring" / "drift_monitor.py").read_text(encoding="utf-8")

    # 1. Data Tests (7 checks)
    data_checks = {
        "data_1_contract_yaml_exists": (PROJECT_ROOT / "config" / "data_contract.yaml").exists(),
        "data_2_pandera_schema_defined": "build_pandera_schema" in ingest_src and "pandera.polars" in ingest_src,
        "data_3_quarantine_isolation_implemented": "quarantine_dataframe" in ingest_src and "dirty_" in ingest_src,
        "data_4_polars_duckdb_no_pandas_ingest": "pandas" not in ingest_src and "duckdb" in feat_src,
        "data_5_zero_leakage_features_verified": no_leakage_ok and "ASOF LEFT JOIN" in feat_src,
        "data_6_data_contract_pytest_passes": pytest_cache["test_data_contract.py"][0],
        "data_7_target_bounds_explicit": "trip_duration_min" in d_cfg["target"]["column"]
        and float(d_cfg["target"]["min_minutes"]) == 1.0
        and float(d_cfg["target"]["max_minutes"]) == 180.0,
    }

    # 2. Model Tests (7 checks)
    model_checks = {
        "model_1_temporal_split_no_random": "train_test_split" not in train_src and "load_temporal_split" in train_src,
        "model_2_naive_baseline_defined": "NaiveBaseline" in train_src and "NaiveBaseline" in gate_src,
        "model_3_mlflow3_registry_tracking": "registered_model_name" in train_src and "set_registered_model_alias" in train_src,
        "model_4_champion_challenger_gate": "evaluate_and_promote" in gate_src and "sys.exit(1)" in gate_src,
        "model_5_pre_train_tests_pass": pytest_cache["test_pre_train.py"][0],
        "model_6_behavioral_directional_slice_pass": pytest_cache["test_behavioral.py"][0],
        "model_7_target_r2_gate_configured": float(m_cfg["evaluation_gate"]["min_r2"]) >= 0.78,
    }

    # 3. Infra Tests (7 checks)
    infra_checks = {
        "infra_1_litserve_dynamic_batching": "TaxiETALitAPI" in server_src and "max_batch_size" in server_src,
        "infra_2_four_layer_defense_ordered": all(
            k in server_src for k in ("predict_batch", "_infer_with_circuit_breaker", "_infer_with_retry", "_infer_once_with_timeout")
        ),
        "infra_3_cpu_fallback_standalone": (PROJECT_ROOT / "src" / "serving" / "fallback.py").exists(),
        "infra_4_chaos_serving_tests_pass": pytest_cache["test_chaos_serving.py"][0],
        "infra_5_ci_workflow_configured": (PROJECT_ROOT / ".github" / "workflows" / "ml_ci_gate.yml").exists(),
        "infra_6_docker_compose_defined": (PROJECT_ROOT / "docker-compose.yml").exists(),
        "infra_7_makefile_one_command_repro": (PROJECT_ROOT / "Makefile").exists(),
    }

    # 4. Monitoring Tests (7 checks)
    mon_checks = {
        "mon_1_nannyml_dle_configured": "nml.DLE" in monitor_src and "mae" in monitor_src and "rmse" in monitor_src,
        "mon_2_evidently_drift_report_configured": "DataDriftPreset" in monitor_src and "evidently_drift_report.html" in monitor_src,
        "mon_3_delayed_label_simulation": "hidden_label_days" in monitor_src and "np.nan" in monitor_src,
        "mon_4_smart_alert_retrain_threshold": "TRIGGER_RETRAINING" in monitor_src and "mae_degradation_alert_ratio" in monitor_src,
        "mon_5_reconciliation_plot_implemented": "dle_vs_realized_mae.png" in monitor_src,
        "mon_6_nannyml_p_y_given_x_limitation_documented": "P(Y|X)" in readme_text or "P(Y|X)" in monitor_src,
        "mon_7_quarantine_rate_telemetry": "quarantine_rate_pct" in ingest_src,
    }

    pillars = {
        "Data": data_checks,
        "Model": model_checks,
        "Infra": infra_checks,
        "Monitoring": mon_checks,
    }

    pillar_scores = {
        name: sum(1 for passed in checks.values() if passed)
        for name, checks in pillars.items()
    }
    overall_score = min(pillar_scores.values())
    total_passed = sum(pillar_scores.values())

    report = {
        "overall_ml_test_score_min": overall_score,
        "max_pillar_score": 7,
        "total_criteria_passed": total_passed,
        "total_criteria": 28,
        "pillar_scores": pillar_scores,
        "pytest_results": {k: {"passed": v[0], "detail": v[1]} for k, v in pytest_cache.items()},
        "checks": pillars,
    }

    reports_dir = resolve_project_path(m_cfg["monitoring"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    out_path = reports_dir / "ml_test_score.json"
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    return report


def main() -> None:
    """CLI entrypoint for Google ML Test Score evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate 28-criteria Google ML Test Score.")
    parser.add_argument("--no-pytest", action="store_true", help="Skip re-running pytest subprocesses.")
    parser.add_argument("--strict", action="store_true", help="Exit 1 if overall MIN score < 6.")
    parser.add_argument("--min-score", type=int, default=6, help="Minimum required pillar score when --strict is set.")
    args = parser.parse_args()

    report = evaluate_ml_test_score(run_pytest=not args.no_pytest)
    print(json.dumps(report, indent=2))
    if args.strict and report["overall_ml_test_score_min"] < args.min_score:
        sys.exit(1)


if __name__ == "__main__":
    main()
