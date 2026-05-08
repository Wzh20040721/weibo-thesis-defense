"""Configuration loader for the experiment framework.

This module handles loading and validation of experiment configurations.
Configurations are YAML files that control:
- Label construction method
- Feature groups and individual features to enable/disable
- Model selection and parameters
- Data split settings
- Experiment metadata
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any
import yaml


@dataclass
class LabelingConfig:
    """Label construction configuration."""
    method: str = "hot_binary_v1"  # Label construction method name
    # For hot_binary_v1:
    selection_quantile: float = 0.8  # Top X% for calibration subset
    label_quantile: float = 0.8  # Top X% as hot
    # For hot_binary_top5:
    interaction_quantile: float = 0.95  # Top X% for interaction calibration
    # For hot_binary_followers:
    group_boundaries: list[float] = field(default_factory=lambda: [1000, 10000, 100000, 1000000])  # Follower group boundaries
    # For future multi-class / regression:
    # num_classes: int = 3
    # threshold_percentiles: list[float] = None


@dataclass
class FeatureGroupConfig:
    """Configuration for a feature group."""
    enabled: bool = True
    # Individual feature overrides (feature_name -> enabled: bool)
    features: dict[str, bool] = field(default_factory=dict)


@dataclass
class TfidfConfig:
    """TF-IDF feature configuration."""
    enabled: bool = True
    max_features: int = 1000
    min_df: int = 50
    max_df: float = 0.9
    ngram_range: tuple[int, int] = (1, 2)
    sublinear_tf: bool = True
    use_svd: bool = True
    svd_components: int = 20
    cache_suffix: str = ""
    cache_dir: str = "experiments/cache"


@dataclass
class TopicConfig:
    """LDA Topic feature configuration."""
    enabled: bool = True
    n_topics: int = 15
    max_features: int = 3000
    min_df: int = 30
    max_df: float = 0.85
    exclude_ai_topics: bool = True


@dataclass
class FeatureConfig:
    """Feature layer configuration."""
    text_features: FeatureGroupConfig = field(default_factory=FeatureGroupConfig)
    time_features: FeatureGroupConfig = field(default_factory=FeatureGroupConfig)
    stat_features: FeatureGroupConfig = field(default_factory=FeatureGroupConfig)
    sentiment_features: FeatureGroupConfig = field(default_factory=FeatureGroupConfig)
    tfidf: TfidfConfig = field(default_factory=TfidfConfig)
    topic_features: TopicConfig = field(default_factory=TopicConfig)
    # Which pre-built feature sets to build (A, AB, D, PACK)
    build_sets: list[str] = field(default_factory=lambda: ["A", "AB", "D"])


@dataclass
class DataSplitConfig:
    """Data split configuration."""
    test_size: float = 0.2
    random_state: int = 42
    stratify: bool = True


@dataclass
class ModelConfig:
    """Model configuration."""
    # Legacy model ID for backward compatibility (A, B, C, D, E, F, G, H)
    model_id: str | None = None
    name: str = "xgboost"  # Model name: logistic_regression, xgboost, lightgbm, catboost, random_forest
    # Task type: binary, multiclass, regression
    task_type: str = "binary"
    # Feature set to use: A, AB, D, PACK
    feature_set: str = "A"
    # For xgboost:
    n_estimators: int = 300
    max_depth: int = 4
    learning_rate: float = 0.06
    subsample: float = 0.9
    colsample_bytree: float = 0.9
    min_child_weight: int = 1
    gamma: float = 0.0
    reg_alpha: float = 0.0
    reg_lambda: float = 1.0
    scale_pos_weight: float | None = None
    max_delta_step: int = 0  # XGBoost parameter for imbalanced data
    # For logistic_regression:
    max_iter: int = 1000
    solver: str = "liblinear"
    # Class weight for imbalanced data
    class_weight: str = "balanced"  # None, "balanced", or dict {0: weight0, 1: weight1}
    # Early stopping
    early_stopping_rounds: int = 25
    # Random state for reproducibility
    random_state: int = 42
    # Model-specific settings
    # For Model C: prediction threshold
    prediction_threshold: float = 0.5
    # For Model E: hard negative mining
    hard_negative_threshold: float = 0.6
    hard_negative_weight: float = 1.8
    # For Model H: two-stage settings
    target_recall: float = 0.98
    uncertain_lower_ratio: float = 0.5
    uncertain_upper_ratio: float = 1.5
    # Stage 1 parameters (for Model H)
    stage1_n_estimators: int = 150
    stage1_max_depth: int = 4
    stage1_learning_rate: float = 0.08
    # Stage 2 parameters (for Model H)
    stage2_min_samples: int = 10
    stage2_n_estimators: int = 75
    stage2_max_depth: int = 3
    stage2_learning_rate: float = 0.12
    # For Model G: stacking
    base_models: list[str] | None = None  # e.g., ["C", "F", "H"]
    # For CatBoost (Model F)
    catboost_iterations: int = 300
    catboost_depth: int = 6
    catboost_learning_rate: float = 0.05


@dataclass
class ExperimentConfig:
    """Main experiment configuration."""
    # Experiment metadata
    experiment_name: str = "default_experiment"
    experiment_version: str = "v1"
    description: str = ""

    # Data configuration
    data_version: str = "weibo_ai_cleaned"
    use_feature_cache: bool = True

    # Layer configurations
    labeling: LabelingConfig = field(default_factory=LabelingConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    data_split: DataSplitConfig = field(default_factory=DataSplitConfig)
    model: ModelConfig = field(default_factory=ModelConfig)

    # Output configuration
    output_dir: str = "experiments/results"
    save_predictions: bool = True
    save_model: bool = True
    save_plots: bool = True

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ExperimentConfig":
        """Load configuration from YAML file."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")

        with open(path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)

        return cls._from_dict(data)

    @classmethod
    def from_json(cls, path: str | Path) -> "ExperimentConfig":
        """Load configuration from JSON file."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")

        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        return cls._from_dict(data)

    @classmethod
    def _from_dict(cls, data: dict[str, Any]) -> "ExperimentConfig":
        """Create config from dictionary."""
        if data is None:
            return cls()

        # Handle nested configs
        labeling_data = data.get('labeling', {})
        features_data = data.get('features', {})
        data_split_data = data.get('data_split', {})
        model_data = data.get('model', {})

        # Process TF-IDF config
        tfidf_data = features_data.get('tfidf', {})
        if 'ngram_range' in tfidf_data and isinstance(tfidf_data['ngram_range'], list):
            tfidf_data['ngram_range'] = tuple(tfidf_data['ngram_range'])

        # Process feature group configs
        for group_name in ['text_features', 'time_features', 'stat_features', 'sentiment_features']:
            if group_name in features_data and isinstance(features_data[group_name], dict):
                features_data[group_name] = FeatureGroupConfig(**features_data[group_name])

        if 'tfidf' in features_data:
            features_data['tfidf'] = TfidfConfig(**features_data['tfidf'])

        if 'topic_features' in features_data:
            features_data['topic_features'] = TopicConfig(**features_data['topic_features'])

        # Process model config
        model_config = ModelConfig(**model_data) if model_data else ModelConfig()

        return cls(
            experiment_name=data.get('experiment_name', 'default_experiment'),
            experiment_version=data.get('experiment_version', 'v1'),
            description=data.get('description', ''),
            data_version=data.get('data_version', 'weibo_ai_cleaned'),
            use_feature_cache=data.get('use_feature_cache', True),
            labeling=LabelingConfig(**labeling_data) if labeling_data else LabelingConfig(),
            features=FeatureConfig(**features_data) if features_data else FeatureConfig(),
            data_split=DataSplitConfig(**data_split_data) if data_split_data else DataSplitConfig(),
            model=model_config,
            output_dir=data.get('output_dir', 'experiments/results'),
            save_predictions=data.get('save_predictions', True),
            save_model=data.get('save_model', True),
            save_plots=data.get('save_plots', True),
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert config to dictionary."""
        result = asdict(self)

        # Convert tuples to lists for YAML compatibility
        if 'ngram_range' in result.get('features', {}).get('tfidf', {}):
            result['features']['tfidf']['ngram_range'] = list(
                result['features']['tfidf']['ngram_range']
            )

        return result

    def save(self, path: str | Path) -> None:
        """Save configuration to YAML file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, 'w', encoding='utf-8') as f:
            yaml.dump(self.to_dict(), f, allow_unicode=True, default_flow_style=False)


def get_default_config() -> ExperimentConfig:
    """Get default experiment configuration."""
    return ExperimentConfig()


# Preset configurations for common experiments
PRESETS = {
    "binary_hot_v1": ExperimentConfig(
        experiment_name="binary_hot_v1",
        labeling=LabelingConfig(
            method="hot_binary_v1",
            selection_quantile=0.8,
            label_quantile=0.8,
        ),
        features=FeatureConfig(
            build_sets=["A", "AB", "D"],
        ),
        model=ModelConfig(
            name="xgboost",
            task_type="binary",
        ),
    ),
    "binary_hot_top5_v1": ExperimentConfig(
        experiment_name="binary_hot_top5_v1",
        labeling=LabelingConfig(
            method="hot_binary_v1",
            selection_quantile=0.95,
            label_quantile=0.95,
        ),
        features=FeatureConfig(
            build_sets=["A", "AB"],
        ),
        model=ModelConfig(
            name="xgboost",
            task_type="binary",
        ),
    ),
    "logistic_baseline": ExperimentConfig(
        experiment_name="logistic_baseline",
        labeling=LabelingConfig(
            method="hot_binary_v1",
        ),
        features=FeatureConfig(
            build_sets=["A"],
        ),
        model=ModelConfig(
            name="logistic_regression",
            task_type="binary",
        ),
    ),
}
