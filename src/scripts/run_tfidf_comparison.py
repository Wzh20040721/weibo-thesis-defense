#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Run comprehensive model comparison across different TF-IDF vocabulary sizes.

This script runs models A-H under 4 TF-IDF conditions:
- TF-IDF max_features=1000
- TF-IDF max_features=5000
- TF-IDF max_features=10000
- No TF-IDF limit (None)

Uses the existing experiment framework with configuration files to leverage caching.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import psutil
import tracemalloc

ROOT = Path(__file__).resolve().parents[2]
CONFIG_ROOT = Path("D:/LearningResources/毕业论文/configs/experiments")
EXPERIMENTS_DIR = ROOT / "experiments"
RESULTS_DIR = EXPERIMENTS_DIR / "results"
sys.path.insert(0, str(ROOT / "src"))

from weibo_thesis.config.loader import ExperimentConfig
from weibo_thesis.experiment.model_suite_runner import run_model_suite


TFIDF_CONDITIONS = [
    {"name": "tfidf_1000", "max_features": 1000, "condition_label": "max_features=1000"},
    {"name": "tfidf_5000", "max_features": 5000, "condition_label": "max_features=5000"},
    {"name": "tfidf_10000", "max_features": 10000, "condition_label": "max_features=10000"},
    {"name": "tfidf_unlimited", "max_features": None, "condition_label": "no limit"},
]

ALL_MODELS = ["A", "B", "C", "D", "E", "F", "G", "H"]


def get_timestamp():
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def create_temp_config(base_config: ExperimentConfig, max_features: int | None) -> Path:
    """Create a temporary configuration file with specified max_features."""
    temp_dir = EXPERIMENTS_DIR / "temp_configs"
    temp_dir.mkdir(parents=True, exist_ok=True)
    
    # Create modified config
    config = base_config
    if max_features is not None:
        config.features.tfidf.max_features = max_features
    else:
        # Set to a very large number to effectively remove the limit
        config.features.tfidf.max_features = 1000000
    
    # Generate filename
    max_feat_str = str(max_features) if max_features else "unlimited"
    timestamp = get_timestamp()
    config_path = temp_dir / f"tfidf_{max_feat_str}_{timestamp}.yaml"
    
    # Save config
    config.save(config_path)
    return config_path


def run_experiment(
    config_path: Path,
    model_ids: list[str],
) -> dict:
    """Run a single experiment configuration."""
    tracemalloc.start()
    start_time = time.time()
    start_memory = psutil.Process().memory_info().rss / 1024 / 1024

    try:
        result = run_model_suite(config_path, include_models=model_ids)
        elapsed = time.time() - start_time
        current_memory = psutil.Process().memory_info().rss / 1024 / 1024
        peak_memory = tracemalloc.get_traced_memory()[1] / 1024 / 1024
        tracemalloc.stop()

        return {
            "success": True,
            "elapsed_seconds": elapsed,
            "start_memory_mb": start_memory,
            "peak_memory_mb": peak_memory,
            "end_memory_mb": current_memory,
            "memory_delta_mb": current_memory - start_memory,
            "result": result,
        }
    except Exception as e:
        elapsed = time.time() - start_time
        tracemalloc.stop()
        return {
            "success": False,
            "elapsed_seconds": elapsed,
            "error": str(e),
        }


def extract_metrics(result: dict, tfidf_name: str) -> list[dict]:
    """Extract metrics from experiment results."""
    import pandas as pd
    rows = []
    for model_id, res in result.get("results", {}).items():
        test_metrics = res.get("test_metrics", {})
        row = {
            "tfidf_condition": tfidf_name,
            "model_id": model_id,
            "feature_set": res.get("feature_set", ""),
            "test_f1": test_metrics.get("f1"),
            "test_precision": test_metrics.get("precision"),
            "test_recall": test_metrics.get("recall"),
            "test_roc_auc": test_metrics.get("roc_auc"),
            "test_pr_auc": test_metrics.get("pr_auc"),
        }
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(
        description="Run model comparison across TF-IDF vocabulary sizes",
    )
    parser.add_argument(
        "--models", "-m",
        nargs="+",
        choices=ALL_MODELS,
        default=ALL_MODELS,
        help="Models to run (default: all A-H)",
    )
    parser.add_argument(
        "--conditions", "-c",
        nargs="+",
        choices=[c["name"] for c in TFIDF_CONDITIONS],
        default=[c["name"] for c in TFIDF_CONDITIONS],
        help="TF-IDF conditions to test (default: all)",
    )

    args = parser.parse_args()

    base_config_path = CONFIG_ROOT / "full_model_suite.yaml"
    if not base_config_path.exists():
        print(f"Error: Config file not found: {base_config_path}")
        sys.exit(1)

    base_config = ExperimentConfig.from_yaml(base_config_path)

    output_dir = RESULTS_DIR / "tfidf_comparison"
    timestamp = get_timestamp()
    run_dir = output_dir / f"run_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    selected_conditions = [
        c for c in TFIDF_CONDITIONS
        if c["name"] in args.conditions
    ]

    print("=" * 70)
    print("TF-IDF Comparison Experiment")
    print("=" * 70)
    print(f"Models: {', '.join(args.models)}")
    print(f"Conditions: {len(selected_conditions)}")
    print(f"Total experiments: {len(selected_conditions)}")
    print(f"Output: {run_dir}")
    print("=" * 70)

    all_metrics = []
    errors = []

    exp_num = 0
    for cond in selected_conditions:
        cond_name = cond["name"]
        cond_label = cond["condition_label"]
        max_feat = cond["max_features"]

        exp_num += 1
        print()
        print("=" * 70)
        print(f"EXPERIMENT {exp_num}/{len(selected_conditions)}")
        print(f"  TF-IDF condition: {cond_name} ({cond_label})")
        print(f"  Models: {', '.join(args.models)}")
        print("=" * 70)

        # Create temporary config
        config_path = create_temp_config(base_config, max_feat)
        print(f"  Using config: {config_path.name}")

        exp_start = time.time()
        exp_result = run_experiment(
            config_path=config_path,
            model_ids=args.models,
        )
        exp_elapsed = time.time() - exp_start

        # Clean up temporary config
        config_path.unlink(missing_ok=True)

        if exp_result["success"]:
            print(f"  ✓ Completed in {exp_elapsed:.1f}s")
            print(f"    Peak memory: {exp_result['peak_memory_mb']:.1f} MB")

            extracted = extract_metrics(exp_result["result"], cond_name)
            for row in extracted:
                all_metrics.append(row)

            for model_id, res in exp_result["result"]["results"].items():
                test_metrics = res.get("test_metrics", {})
                print(f"    Model {model_id}: F1={test_metrics.get('f1', 0):.4f}, "
                      f"ROC-AUC={test_metrics.get('roc_auc', 0):.4f}")
        else:
            print(f"  ✗ Failed: {exp_result.get('error', 'Unknown error')}")
            errors.append({
                "condition": cond_name,
                "error": exp_result.get("error", "Unknown error"),
            })

        gc.collect()

    print()
    print("=" * 70)
    print("FINAL SUMMARY")
    print("=" * 70)

    if all_metrics:
        import pandas as pd
        results_df = pd.DataFrame(all_metrics)
        results_path = run_dir / "all_results.csv"
        results_df.to_csv(results_path, index=False, encoding="utf-8-sig")
        print(f"Results saved to: {results_path}")
        print()

        pivot_f1 = results_df.pivot(index="model_id", columns="tfidf_condition", values="test_f1")
        pivot_auc = results_df.pivot(index="model_id", columns="tfidf_condition", values="test_roc_auc")

        print("Test F1 by Model and TF-IDF Condition:")
        print(pivot_f1.to_string())
        print()
        print("Test ROC-AUC by Model and TF-IDF Condition:")
        print(pivot_auc.to_string())
        print()

        for _, row in results_df.iterrows():
            print(f"  {row['model_id']} | {row['tfidf_condition']} | "
                  f"F1={row['test_f1']:.4f} | AUC={row['test_roc_auc']:.4f} | "
                  f"P={row['test_precision']:.4f} R={row['test_recall']:.4f}")

    if errors:
        errors_path = run_dir / "errors.json"
        with open(errors_path, "w", encoding="utf-8") as f:
            json.dump(errors, f, ensure_ascii=False, indent=2)
        print()
        print(f"Errors saved to: {errors_path}")

    log_data = {
        "timestamp": timestamp,
        "output_dir": str(run_dir),
        "conditions": [
            {"name": c["name"], "max_features": c["max_features"], "label": c["condition_label"]}
            for c in selected_conditions
        ],
        "models": args.models,
        "total_experiments": len(selected_conditions),
        "successful": len(selected_conditions) - len(errors),
        "failed": len(errors),
        "results_file": str(results_path) if all_metrics else None,
        "errors_file": str(errors_path) if errors else None,
    }
    log_path = run_dir / "experiment_log.json"
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(log_data, f, ensure_ascii=False, indent=2)

    print()
    print(f"Log saved to: {log_path}")
    print(f"Output directory: {run_dir}")

    if errors:
        sys.exit(1)


if __name__ == "__main__":
    main()
