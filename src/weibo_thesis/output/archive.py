"""Experiment result archiving utilities.

This module provides automatic archiving of experiment results:
- Configuration snapshot
- Metrics and evaluation results
- Predictions and model artifacts
- Logs and metadata
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, asdict, field
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass
class ArchiveConfig:
    """Configuration for experiment archiving."""
    output_dir: str = "experiments/results"
    save_predictions: bool = True
    save_model: bool = False
    save_plots: bool = True
    save_logs: bool = True


class ExperimentArchive:
    """Manages archiving of experiment results.

    Automatically organizes experiment outputs:
    - configs/ - Configuration snapshot
    - metrics/ - Evaluation metrics
    - predictions/ - Model predictions
    - models/ - Saved model artifacts
    - plots/ - Generated figures
    - logs/ - Run logs
    - metadata.json - Experiment metadata
    """

    def __init__(
        self,
        experiment_name: str,
        experiment_version: str = "v1",
        config: ArchiveConfig | None = None,
    ):
        """Initialize the archive.

        Args:
            experiment_name: Name identifier for the experiment
            experiment_version: Version identifier
            config: Archive configuration
        """
        self.experiment_name = experiment_name
        self.experiment_version = experiment_version
        self.config = config or ArchiveConfig()

        # Create timestamp-based run ID
        self.run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_dir = Path(self.config.output_dir) / f"{experiment_name}_{experiment_version}" / self.run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)

        # Create subdirectories
        self.configs_dir = self.run_dir / "configs"
        self.metrics_dir = self.run_dir / "metrics"
        self.predictions_dir = self.run_dir / "predictions"
        self.models_dir = self.run_dir / "models"
        self.plots_dir = self.run_dir / "plots"
        self.logs_dir = self.run_dir / "logs"
        self.data_dir = self.run_dir / "data"

        for d in [self.configs_dir, self.metrics_dir, self.predictions_dir, self.models_dir, self.plots_dir, self.logs_dir, self.data_dir]:
            d.mkdir(parents=True, exist_ok=True)

        self.start_time = time.time()
        self._log_entries: list[str] = []

    def log(self, message: str) -> None:
        """Add a log entry.

        Args:
            message: Log message
        """
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        entry = f"[{timestamp}] {message}"
        self._log_entries.append(entry)
        print(entry, flush=True)

    def save_config(self, config: dict[str, Any], name: str = "experiment_config") -> Path:
        """Save configuration snapshot.

        Args:
            config: Configuration dictionary
            name: Config file name (without extension)

        Returns:
            Path to saved config file
        """
        path = self.configs_dir / f"{name}.yaml"
        import yaml

        # Convert tuples to lists for YAML
        config_copy = self._make_json_serializable(config)

        with open(path, 'w', encoding='utf-8') as f:
            yaml.dump(config_copy, f, allow_unicode=True, default_flow_style=False)

        return path

    def save_metrics(
        self,
        metrics: pd.DataFrame | dict[str, Any],
        name: str = "metrics",
    ) -> Path:
        """Save evaluation metrics.

        Args:
            metrics: Metrics DataFrame or dictionary
            name: File name (without extension)

        Returns:
            Path to saved metrics file
        """
        path = self.metrics_dir / f"{name}.csv"

        if isinstance(metrics, dict):
            metrics = pd.DataFrame([metrics])

        metrics.to_csv(path, index=False, encoding="utf-8-sig")
        return path

    def save_predictions(
        self,
        predictions: pd.DataFrame | dict[str, Any],
        name: str = "predictions",
    ) -> Path | None:
        """Save model predictions.

        Args:
            predictions: Predictions DataFrame or dictionary
            name: File name (without extension)

        Returns:
            Path to saved predictions or None if saving disabled
        """
        if not self.config.save_predictions:
            return None

        path = self.predictions_dir / f"{name}.csv"

        if isinstance(predictions, dict):
            predictions = pd.DataFrame([predictions])

        predictions.to_csv(path, index=False, encoding="utf-8-sig")
        return path

    def save_model(self, model: Any, name: str = "model") -> Path | None:
        """Save model artifact.

        Args:
            model: Model object to save
            name: File name (without extension)

        Returns:
            Path to saved model or None if saving disabled
        """
        if not self.config.save_model:
            return None

        import joblib

        path = self.models_dir / f"{name}.joblib"
        joblib.dump(model, path)
        return path

    def save_plot(self, figure: Any, name: str) -> Path | None:
        """Save a matplotlib figure.

        Args:
            figure: Matplotlib figure
            name: File name (without extension)

        Returns:
            Path to saved plot or None if saving disabled
        """
        if not self.config.save_plots:
            return None

        path = self.plots_dir / f"{name}.png"
        figure.savefig(path, dpi=300, bbox_inches="tight")
        return path

    def save_test_data(
        self,
        X_test: Any,
        y_test: Any,
        y_score: Any,
        feature_names: list[str] | None = None,
    ) -> dict[str, Path]:
        """Save test data for later summary analysis.

        Saves:
        - X_test.npz: Test features (sparse matrix)
        - y_test.npy: True labels
        - y_score.npy: Prediction scores (positive class probability)
        - feature_names.json: Feature names list

        Args:
            X_test: Test feature matrix
            y_test: True test labels
            y_score: Prediction scores for positive class
            feature_names: Optional list of feature names

        Returns:
            Dictionary of saved file paths
        """
        import numpy as np
        from scipy import sparse

        saved_paths = {}

        X_path = self.data_dir / "X_test.npz"
        if sparse.issparse(X_test):
            sparse.save_npz(X_path, X_test)
        else:
            sparse.csr_matrix(X_test).save_npz(X_path)
        saved_paths["X_test"] = X_path

        y_path = self.data_dir / "y_test.npy"
        np.save(y_path, np.asarray(y_test))
        saved_paths["y_test"] = y_path

        score_path = self.data_dir / "y_score.npy"
        np.save(score_path, np.asarray(y_score))
        saved_paths["y_score"] = score_path

        if feature_names:
            names_path = self.data_dir / "feature_names.json"
            names_path.write_text(
                json.dumps(feature_names, ensure_ascii=False),
                encoding="utf-8",
            )
            saved_paths["feature_names"] = names_path

        return saved_paths

    def save_metadata(
        self,
        metadata: dict[str, Any],
        extra_info: dict[str, Any] | None = None,
    ) -> Path:
        """Save experiment metadata.

        Args:
            metadata: Main metadata dictionary
            extra_info: Additional experiment info

        Returns:
            Path to saved metadata file
        """
        elapsed = time.time() - self.start_time

        full_metadata = {
            "experiment_name": self.experiment_name,
            "experiment_version": self.experiment_version,
            "run_id": self.run_id,
            "run_directory": str(self.run_dir),
            "elapsed_seconds": elapsed,
            **metadata,
        }

        if extra_info:
            full_metadata.update(extra_info)

        path = self.run_dir / "metadata.json"
        path.write_text(
            json.dumps(full_metadata, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return path

    def finalize(self, summary: dict[str, Any] | None = None) -> Path:
        """Finalize the archive and save all remaining artifacts.

        Args:
            summary: Optional summary dictionary

        Returns:
            Path to the run directory
        """
        # Save logs
        if self.config.save_logs and self._log_entries:
            log_path = self.logs_dir / "experiment_log.txt"
            log_path.write_text("\n".join(self._log_entries), encoding="utf-8")

        # Save metadata
        metadata = {
            "elapsed_seconds": time.time() - self.start_time,
            "log_entries_count": len(self._log_entries),
        }

        if summary:
            metadata["summary"] = self._make_json_serializable(summary)

        self.save_metadata(metadata)

        return self.run_dir

    @staticmethod
    def _make_json_serializable(obj: Any) -> Any:
        """Convert object to JSON-serializable form."""
        if isinstance(obj, dict):
            return {k: ExperimentArchive._make_json_serializable(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [ExperimentArchive._make_json_serializable(item) for item in obj]
        if isinstance(obj, (set, frozenset)):
            return list(obj)
        if isinstance(obj, Path):
            return str(obj)
        if hasattr(obj, "__dict__"):
            return str(obj)
        try:
            json.dumps(obj)
            return obj
        except (TypeError, ValueError):
            return str(obj)

    @property
    def run_path(self) -> Path:
        """Get the run directory path."""
        return self.run_dir


__all__ = [
    "ExperimentArchive",
    "ArchiveConfig",
]
