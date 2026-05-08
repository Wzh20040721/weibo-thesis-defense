#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Main entry point for running experiments.

Usage:
    python run_experiment.py configs/experiments/binary_hot_v1.yaml
    python run_experiment.py --config configs/experiments/logistic_baseline.yaml
    python run_experiment.py --list-presets
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Add src to path for imports
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from weibo_thesis.config.loader import PRESETS
from weibo_thesis.experiment import run_experiment


def main():
    parser = argparse.ArgumentParser(
        description="Run a configured ML experiment",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "config",
        nargs="?",
        help="Path to YAML config file",
    )
    parser.add_argument(
        "--config",
        "-c",
        dest="config_alt",
        help="Path to YAML config file (alternative)",
    )
    parser.add_argument(
        "--list-presets",
        action="store_true",
        help="List available preset configurations",
    )
    parser.add_argument(
        "--preset",
        "-p",
        dest="preset_name",
        help="Run a preset configuration by name",
    )

    args = parser.parse_args()

    # List presets
    if args.list_presets:
        print("Available preset configurations:")
        for name in PRESETS.keys():
            print(f"  - {name}")
        return

    # Determine config source
    config_path = args.config or args.config_alt or args.preset_name

    if args.preset_name and args.preset_name in PRESETS:
        # Use preset
        config = PRESETS[args.preset_name]
        print(f"Running preset: {args.preset_name}")
        print(f"Description: {config.description}")
    elif config_path:
        # Load from file
        config_path = Path(config_path)
        if not config_path.exists():
            print(f"Error: Config file not found: {config_path}")
            sys.exit(1)
        print(f"Loading config from: {config_path}")
        config = config_path
    else:
        print("Error: Please provide a config file path or use --preset")
        print("Available presets:", list(PRESETS.keys()))
        sys.exit(1)

    # Run experiment
    print("=" * 60)
    try:
        result = run_experiment(config)
        print("=" * 60)
        print(f"Experiment completed successfully!")
        print(f"Results saved to: {result.archive_path}")
        print(f"Elapsed time: {result.elapsed_seconds:.2f} seconds")
        print("\nMetrics:")
        for name, value in result.metrics.items():
            print(f"  {name}: {value:.4f}")
    except Exception as e:
        print(f"Error running experiment: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
