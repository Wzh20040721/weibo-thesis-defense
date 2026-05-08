#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Run all TF-IDF comparison experiments in batch.

This script runs all 32 TF-IDF configuration files (8 models x 4 TF-IDF settings):
- model_{A-H}_{1000,5000,10000,NONE}.yaml

Usage:
    python run_tfidf_batch.py
    python run_tfidf_batch.py --models A B
    python run_tfidf_batch.py --conditions 1000 5000
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import psutil
import tracemalloc
import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "configs" / "experiments"
RESULTS_DIR = ROOT / "experiments" / "results" / "tfidf_comparison"
sys.path.insert(0, str(ROOT / "src"))

from weibo_thesis.config.loader import ExperimentConfig
from weibo_thesis.experiment.runner import run_experiment


ALL_MODELS = ["A", "B", "C", "D", "E", "F", "G", "H"]
TFIDF_CONDITIONS = ["1000", "5000", "10000", "NONE"]


def get_timestamp():
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def get_config_path(model: str, condition: str) -> Path:
    return CONFIG_DIR / f"model_{model}_{condition}.yaml"


def create_config_file(base_config_path: Path, max_features: int | None, output_path: Path):
    """Create a configuration file with specified max_features."""
    # Read base config
    with open(base_config_path, 'r', encoding='utf-8') as f:
        config_data = yaml.safe_load(f)
    
    # Update max_features
    if max_features is not None:
        config_data['features']['tfidf']['max_features'] = max_features
    else:
        # Set to a very large number for NONE condition
        config_data['features']['tfidf']['max_features'] = 1000000
    
    # Update experiment name and description
    base_name = config_data['experiment_name']
    condition_str = str(max_features) if max_features is not None else "NONE"
    config_data['experiment_name'] = f"{base_name}_{condition_str}"
    config_data['description'] = f"{config_data['description']} - max_features={condition_str}"
    
    # Write updated config
    with open(output_path, 'w', encoding='utf-8') as f:
        yaml.dump(config_data, f, default_flow_style=False, allow_unicode=True)


def run_single_experiment(config_path: Path) -> dict:
    """Run a single experiment configuration."""
    tracemalloc.start()
    start_time = time.time()
    start_memory = psutil.Process().memory_info().rss / 1024 / 1024

    try:
        result = run_experiment(config_path)
        elapsed = time.time() - start_time
        current_memory = psutil.Process().memory_info().rss / 1024 / 1024
        peak_memory = tracemalloc.get_traced_memory()[1] / 1024 / 1024
        tracemalloc.stop()

        return {
            "success": True,
            "config": str(config_path.name),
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
            "config": str(config_path.name),
            "elapsed_seconds": elapsed,
            "error": str(e),
        }


def main():
    parser = argparse.ArgumentParser(
        description="Run all TF-IDF comparison experiments",
        formatter_class=argparse.RawDescriptionHelpFormatter,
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
        choices=TFIDF_CONDITIONS,
        default=TFIDF_CONDITIONS,
        help="TF-IDF conditions to test (default: all 1000,5000,10000,NONE)",
    )

    args = parser.parse_args()

    timestamp = get_timestamp()
    run_dir = RESULTS_DIR / f"batch_run_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    # Collect all config files to run
    config_files = []
    for model in args.models:
        base_config_path = CONFIG_DIR / f"model_{model}.yaml"
        if not base_config_path.exists():
            print(f"Warning: Base config file not found: {base_config_path}")
            continue
        
        for condition in args.conditions:
            if condition == "NONE":
                max_features = None
            else:
                max_features = int(condition)
            
            config_path = get_config_path(model, condition)
            # Create config file if it doesn't exist
            if not config_path.exists():
                create_config_file(base_config_path, max_features, config_path)
                print(f"Created config file: {config_path}")
            
            config_files.append(config_path)

    total_runs = len(config_files)
    if total_runs == 0:
        print("No config files found to run")
        sys.exit(1)

    print("=" * 70)
    print("TF-IDF Batch Experiment Run")
    print("=" * 70)
    print(f"Models: {', '.join(args.models)}")
    print(f"Conditions: {', '.join(args.conditions)}")
    print(f"Total experiments: {total_runs}")
    print(f"Output directory: {run_dir}")
    print("=" * 70)

    all_results = []
    errors = []

    run_num = 0
    for config_path in config_files:
        run_num += 1
        config_name = config_path.name
        model_id = config_name.split('_')[1]
        tfidf_cond = config_name.split('_')[2].replace('.yaml', '')

        print()
        print("-" * 70)
        print(f"Run {run_num}/{total_runs}: {config_name}")
        print(f"  Model: {model_id}, TF-IDF: {tfidf_cond}")
        print("-" * 70)

        result = run_single_experiment(config_path)

        if result["success"]:
            print(f"  Completed in {result['elapsed_seconds']:.1f}s")
            print(f"    Peak memory: {result['peak_memory_mb']:.1f} MB")
            
            # Extract test metrics
            test_metrics = result["result"].get("metrics", {})
            if test_metrics:
                print(f"    F1: {test_metrics.get('f1', 0):.4f}")
                print(f"    ROC-AUC: {test_metrics.get('roc_auc', 0):.4f}")
                print(f"    Precision: {test_metrics.get('precision', 0):.4f}")
                print(f"    Recall: {test_metrics.get('recall', 0):.4f}")
            
            # Add to results
            all_results.append({
                "model": model_id,
                "tfidf_condition": tfidf_cond,
                "config": config_name,
                "elapsed_seconds": result["elapsed_seconds"],
                "peak_memory_mb": result["peak_memory_mb"],
                "test_f1": test_metrics.get("f1"),
                "test_roc_auc": test_metrics.get("roc_auc"),
                "test_precision": test_metrics.get("precision"),
                "test_recall": test_metrics.get("recall"),
                "experiment_path": str(result["result"].archive_path),
            })
        else:
            print(f"  Failed: {result.get('error', 'Unknown error')}")
            errors.append({
                "config": config_name,
                "model": model_id,
                "tfidf_condition": tfidf_cond,
                "error": result.get("error", "Unknown error"),
            })

    print()
    print("=" * 70)
    print("FINAL SUMMARY")
    print("=" * 70)

    if all_results:
        import pandas as pd
        results_df = pd.DataFrame(all_results)
        results_path = run_dir / "batch_results.csv"
        results_df.to_csv(results_path, index=False, encoding="utf-8-sig")
        print(f"Results saved to: {results_path}")
        print()

        # Pivot tables for better visualization
        pivot_f1 = results_df.pivot(index="model", columns="tfidf_condition", values="test_f1")
        pivot_auc = results_df.pivot(index="model", columns="tfidf_condition", values="test_roc_auc")

        print("Test F1 by Model and TF-IDF Condition:")
        print(pivot_f1.to_string())
        print()
        print("Test ROC-AUC by Model and TF-IDF Condition:")
        print(pivot_auc.to_string())
        print()

        # Memory and time statistics
        time_stats = results_df["elapsed_seconds"].describe()
        memory_stats = results_df["peak_memory_mb"].describe()
        print("Time statistics (seconds):")
        print(time_stats)
        print()
        print("Memory statistics (MB):")
        print(memory_stats)

    if errors:
        errors_path = run_dir / "errors.json"
        with open(errors_path, "w", encoding="utf-8") as f:
            json.dump(errors, f, ensure_ascii=False, indent=2)
        print()
        print(f"Errors saved to: {errors_path}")

    log_data = {
        "timestamp": timestamp,
        "output_dir": str(run_dir),
        "models": args.models,
        "conditions": args.conditions,
        "total_experiments": total_runs,
        "successful": len(all_results),
        "failed": len(errors),
        "results_file": str(results_path) if all_results else None,
        "errors_file": str(errors_path) if errors else None,
    }
    log_path = run_dir / "batch_log.json"
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(log_data, f, ensure_ascii=False, indent=2)

    print()
    print(f"Batch log saved to: {log_path}")
    print(f"Output directory: {run_dir}")

    if errors:
        sys.exit(1)


if __name__ == "__main__":
    main()