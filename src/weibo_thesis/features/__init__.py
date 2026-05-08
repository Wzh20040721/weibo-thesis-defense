"""Feature layer - feature construction for modeling.

This module provides a structured feature construction framework:

Feature Groups (Individual Features):
- TextFeatureGroup: Text-derived features (length, punctuation, etc.)
- TimeFeatureGroup: Temporal features (day of week, hour, weekend, holiday)
- StatFeatureGroup: Statistical features from engagement metrics
- SentimentFeatureGroup: Sentiment score features
- TfidfFeatureGroup: TF-IDF word vector features with SVD

Feature Sets (Original Model A-H):
- FeatureSetBuilder: Complete feature set construction for original models
- build_feature_sets_v2: Convenience function for Feature A/AB/D/PACK
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse

# Re-export commonly used items
from .base import FeatureGroup, FeatureResult, register_feature_group
from .text_features import TextFeatureGroup, build_text_features
from .time_features import TimeFeatureGroup, build_time_features
from .stat_features import StatFeatureGroup, build_stat_features
from .sentiment_features import SentimentFeatureGroup, build_sentiment_features
from .tfidf_features import TfidfFeatureGroup, build_tfidf_features, TfidfCache
from .topic_features import TopicFeatureGroup, build_topic_features

# Feature sets for original models A-H
from .feature_sets import (
    FeatureSetResult,
    FeatureSetBuilder,
    build_feature_sets_v2,
    BASE_FEATURE_COLUMNS,
    EXTRA_FEATURE_COLUMNS,
    SENTIMENT_FEATURE_COLUMNS,
)

__all__ = [
    # Base classes
    "FeatureGroup",
    "FeatureResult",
    "register_feature_group",
    # Feature groups
    "TextFeatureGroup",
    "TimeFeatureGroup",
    "StatFeatureGroup",
    "SentimentFeatureGroup",
    "TfidfFeatureGroup",
    "TopicFeatureGroup",
    # Feature construction functions
    "build_text_features",
    "build_time_features",
    "build_stat_features",
    "build_sentiment_features",
    "build_tfidf_features",
    "build_topic_features",
    "TfidfCache",
    # Feature sets for original models
    "FeatureSetResult",
    "FeatureSetBuilder",
    "build_feature_sets_v2",
    "BASE_FEATURE_COLUMNS",
    "EXTRA_FEATURE_COLUMNS",
    "SENTIMENT_FEATURE_COLUMNS",
    # Utility
    "concatenate_features",
    "get_feature_names",
]
