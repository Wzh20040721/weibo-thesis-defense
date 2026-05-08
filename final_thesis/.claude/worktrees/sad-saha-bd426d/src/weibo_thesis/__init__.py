"""Weibo Thesis - Configuration-driven ML Experiment Framework.

This package provides a structured experiment framework for:
- Data loading and cleaning
- Label construction (heat/popularity prediction)
- Feature engineering (text, time, statistical, sentiment, TF-IDF)
- Model training (XGBoost, LightGBM, LogisticRegression, etc.)
- Experiment execution and archiving
"""
from __future__ import annotations

__version__ = "2.0.0"

# Keep backward compatibility with existing code
from .paths import project_paths

# Config module
from .config.loader import (
    ExperimentConfig,
    LabelingConfig,
    FeatureConfig,
    ModelConfig,
    DataSplitConfig,
    TfidfConfig,
    get_default_config,
    PRESETS,
)

# Data module
from .data import load_cleaned_data, load_raw_csvs, clean_weibo_dataframe

# Labeling module
from .labeling import build_labels, build_top5_labels, split_dataset, construct_labels

# Features module
from .features import (
    FeatureGroup,
    FeatureResult,
    TextFeatureGroup,
    TimeFeatureGroup,
    StatFeatureGroup,
    SentimentFeatureGroup,
    TfidfFeatureGroup,
    build_text_features,
    build_time_features,
    build_stat_features,
    build_sentiment_features,
    build_tfidf_features,
)

# Models module
from .models import (
    create_model,
    get_available_models,
    ModelFactory,
)

# Evaluation module
from .evaluation import evaluate_binary_classifier, metrics_frame

# Experiment module
from .experiment import ExperimentRunner, run_experiment

# Output module
from .output import ExperimentArchive, ArchiveConfig

__all__ = [
    # Version
    "__version__",
    # Backward compatibility
    "project_paths",
    # Config
    "ExperimentConfig",
    "LabelingConfig",
    "FeatureConfig",
    "ModelConfig",
    "DataSplitConfig",
    "TfidfConfig",
    "get_default_config",
    "PRESETS",
    # Data
    "load_cleaned_data",
    "load_raw_csvs",
    "clean_weibo_dataframe",
    # Labeling
    "build_labels",
    "build_top5_labels",
    "split_dataset",
    "construct_labels",
    # Features
    "FeatureGroup",
    "FeatureResult",
    "TextFeatureGroup",
    "TimeFeatureGroup",
    "StatFeatureGroup",
    "SentimentFeatureGroup",
    "TfidfFeatureGroup",
    "build_text_features",
    "build_time_features",
    "build_stat_features",
    "build_sentiment_features",
    "build_tfidf_features",
    # Models
    "create_model",
    "get_available_models",
    "ModelFactory",
    # Evaluation
    "evaluate_binary_classifier",
    "metrics_frame",
    # Experiment
    "ExperimentRunner",
    "run_experiment",
    # Output
    "ExperimentArchive",
    "ArchiveConfig",
]
