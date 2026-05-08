#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Run the original model suite (A-H) with YAML configuration.

Usage:
    python run_model_suite.py
    python run_model_suite.py --models A B C
    python run_model_suite.py --config configs/experiments/full_model_suite.yaml
    python run_model_suite.py --single model_C
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Add src to path for imports
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from weibo_thesis.config.loader import ExperimentConfig
from weibo_thesis.experiment.model_suite_runner import run_model_suite


# Model presets mapping
MODEL_PRESETS = {
    "model_A": "configs/experiments/model_A.yaml",
    "model_B": "configs/experiments/model_B.yaml",
    "model_C": "configs/experiments/model_C.yaml",
    "model_D": "configs/experiments/model_D.yaml",
    "model_E": "configs/experiments/model_E.yaml",
    "model_F": "configs/experiments/model_F.yaml",
    "model_G": "configs/experiments/model_G.yaml",
    "model_H": "configs/experiments/model_H.yaml",
    "full_suite": "configs/experiments/full_model_suite.yaml",
}


def main():
    parser = argparse.ArgumentParser(
        description="Run model suite A-H with configuration",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config", "-c",
        help="Path to YAML config file (or preset name like model_A, model_C)",
        default=None,
    )
    parser.add_argument(
        "--models", "-m",
        nargs="+",
        help="Models to run (A B C D E F G H)",
        default=None,
    )
    parser.add_argument(
        "--single", "-s",
        help="Run a single model (e.g., model_A, model_C)",
        default=None,
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="List available models",
    )
    parser.add_argument(
        "--list-presets",
        action="store_true",
        help="List available config presets",
    )

    args = parser.parse_args()

    if args.list_models:
        print("Available models: A, B, C, D, E, F, G, H")
        print()
        print("Model descriptions:")
        print("  A: Logistic Regression + Feature A")
        print("  B: XGBoost + Feature A")
        print("  C: XGBoost + Feature A+B (with threshold tuning)")
        print("  D: XGBoost + Feature D (with SVD)")
        print("  E: XGBoost + A+B + Hard Negative Mining")
        print("  F: CatBoost + PACK features")
        print("  G: Stacking Ensemble (C+F+H)")
        print("  H: Two-Stage XGBoost (target_recall=0.98)")
        return

    if args.list_presets:
        print("Available config presets:")
        for name in MODEL_PRESETS.keys():
            print(f"  - {name}")
        return

    # Determine config path
    config_path = None
    if args.single:
        config_path = MODEL_PRESETS.get(args.single)
        if config_path is None:
            print(f"Error: Unknown model preset '{args.single}'")
            print(f"Available: {list(MODEL_PRESETS.keys())}")
            sys.exit(1)
        config_path = Path(ROOT) / config_path
        include_models = [args.single.replace("model_", "").upper()]
    elif args.config:
        # Check if it's a preset name or a file path
        if args.config in MODEL_PRESETS:
            config_path = Path(ROOT) / MODEL_PRESETS[args.config]
        else:
            config_path = Path(args.config)
        include_models = args.models
    else:
        # Default to full suite
        config_path = Path(ROOT) / MODEL_PRESETS["full_suite"]
        include_models = args.models

    if not config_path.exists():
        print(f"Error: Config file not found: {config_path}")
        sys.exit(1)

    print(f"Loading config from: {config_path}")
    config = ExperimentConfig.from_yaml(config_path)

    print("=" * 60)
    print(f"Running: {config.experiment_name}")
    print(f"Description: {config.description}")
    if include_models:
        print(f"Models: {', '.join(include_models)}")
    else:
        print("Models: ALL (A-H)")
    print("=" * 60)

    try:
        result = run_model_suite(config, include_models=include_models)

        print()
        print("=" * 60)
        print("RESULTS SUMMARY")
        print("=" * 60)
        print(f"Elapsed time: {result['elapsed_seconds']:.2f} seconds")
        print(f"Results saved to: {result['archive_path']}")
        print()
        print("Model Test Metrics:")
        print("-" * 60)
        for model_id, res in result["results"].items():
            m = res["test_metrics"]
            print(f"  {model_id}: F1={m['f1']:.4f}, ROC-AUC={m['roc_auc']:.4f}, "
                  f"Recall={m['recall']:.4f}, Precision={m['precision']:.4f}")

    except Exception as e:
        print(f"Error running model suite: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
