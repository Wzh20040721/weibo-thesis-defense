"""Base classes for the feature construction framework.

This module provides:
- FeatureGroup: Abstract base class for feature groups
- FeatureResult: Dataclass for returning feature construction results
- register_feature_group: Decorator for registering feature groups
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse


@dataclass
class FeatureResult:
    """Result of feature construction.

    Attributes:
        matrix: Feature matrix (sparse or dense)
        feature_names: List of feature names corresponding to columns
        metadata: Additional metadata about the features
        cache_key: Key for caching this feature result
    """
    matrix: sparse.csr_matrix | np.ndarray
    feature_names: list[str]
    metadata: dict[str, Any] = field(default_factory=dict)
    cache_key: str | None = None

    @property
    def shape(self) -> tuple[int, int]:
        """Return (n_samples, n_features)."""
        return self.matrix.shape


class FeatureGroup(ABC):
    """Abstract base class for feature groups.

    A feature group is a collection of related features that share:
    - Common data dependencies
    - Common preprocessing logic
    - Common caching strategy

    Subclasses must implement:
    - name: Group name
    - build(): Build features for the full dataset
    - get_feature_names(): Return list of feature names

    Optional methods:
    - build_individual(): Build a specific individual feature
    - get_metadata(): Return group-specific metadata
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Return the feature group name."""
        pass

    @abstractmethod
    def build(
        self,
        df: pd.DataFrame,
        fit: bool = True,
        **kwargs,
    ) -> FeatureResult:
        """Build all features in this group.

        Args:
            df: Input DataFrame
            fit: If True, fit transformers; if False, transform only
            **kwargs: Additional group-specific parameters

        Returns:
            FeatureResult with feature matrix and names
        """
        pass

    @abstractmethod
    def get_feature_names(self) -> list[str]:
        """Return list of feature names produced by this group."""
        pass

    def build_individual(
        self,
        df: pd.DataFrame,
        feature_name: str,
        fit: bool = True,
        **kwargs,
    ) -> FeatureResult:
        """Build a specific individual feature.

        Default implementation builds all features and extracts the requested one.
        Override this for efficiency if individual features can be built independently.

        Args:
            df: Input DataFrame
            feature_name: Name of the individual feature to build
            fit: If True, fit transformers; if False, transform only

        Returns:
            FeatureResult with the requested feature
        """
        # Default: build all and extract
        result = self.build(df, fit=fit, **kwargs)
        if feature_name not in result.feature_names:
            raise ValueError(f"Feature '{feature_name}' not found in group '{self.name}'")

        idx = result.feature_names.index(feature_name)
        matrix = result.matrix[:, idx:idx+1]
        return FeatureResult(
            matrix=matrix,
            feature_names=[feature_name],
            metadata={feature_name: result.metadata.get(feature_name, {})},
        )

    def get_metadata(self) -> dict[str, Any]:
        """Return group-specific metadata."""
        return {}


# Global registry for feature groups
_FEATURE_GROUP_REGISTRY: dict[str, type[FeatureGroup]] = {}


def register_feature_group(cls: type[FeatureGroup]) -> type[FeatureGroup]:
    """Decorator to register a feature group class.

    Usage:
        @register_feature_group
        class MyFeatureGroup(FeatureGroup):
            ...
    """
    _FEATURE_GROUP_REGISTRY[cls.__name__] = cls
    return cls


def get_registered_feature_groups() -> dict[str, type[FeatureGroup]]:
    """Get all registered feature group classes."""
    return _FEATURE_GROUP_REGISTRY.copy()


def concatenate_features(*results: FeatureResult) -> FeatureResult:
    """Concatenate multiple FeatureResults into one.

    Args:
        *results: Variable number of FeatureResults to concatenate

    Returns:
        Single FeatureResult with concatenated features
    """
    if not results:
        raise ValueError("At least one FeatureResult required")

    # Handle single result
    if len(results) == 1:
        return results[0]

    # Concatenate matrices
    matrices = []
    all_names = []
    all_metadata = {}

    for result in results:
        matrices.append(result.matrix)
        all_names.extend(result.feature_names)
        all_metadata.update(result.metadata)

    # Determine output format
    first_is_sparse = sparse.issparse(results[0].matrix)
    if first_is_sparse:
        concatenated = sparse.hstack(matrices, format="csr")
    else:
        concatenated = np.hstack(matrices)

    return FeatureResult(
        matrix=concatenated,
        feature_names=all_names,
        metadata=all_metadata,
    )


def get_feature_names(*results: FeatureResult) -> list[str]:
    """Get combined feature names from multiple FeatureResults."""
    names = []
    for result in results:
        names.extend(result.feature_names)
    return names
