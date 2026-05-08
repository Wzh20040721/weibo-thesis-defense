"""Base classes for the feature construction framework.

This module provides:
- FeatureGroup: Abstract base class for feature groups
- FeatureResult: Dataclass for returning feature construction results
- register_feature_group: Decorator for registering feature groups
- Cache utilities: Functions for caching feature construction results
"""
from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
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


# ============================================================================
# Cache Utilities
# ============================================================================

def _dataframe_fingerprint(df: pd.DataFrame) -> str:
    """Generate a hash fingerprint for a DataFrame.
    
    Args:
        df: Input DataFrame
        
    Returns:
        SHA-256 hash string of the DataFrame content
    """
    normalized = df.copy()
    normalized = normalized.reindex(sorted(normalized.columns), axis=1)
    for column in normalized.columns:
        if pd.api.types.is_object_dtype(normalized[column]) or pd.api.types.is_string_dtype(
            normalized[column]
        ):
            normalized[column] = normalized[column].fillna("").astype(str)
    hashed = pd.util.hash_pandas_object(normalized, index=True, categorize=False).to_numpy()
    return hashlib.sha256(hashed.tobytes()).hexdigest()


def _resolve_cache_dir(cache_dir: str | Path | None, cache_key: str | None) -> Path | None:
    """Resolve cache directory path.
    
    Args:
        cache_dir: Base cache directory
        cache_key: Optional subdirectory key
        
    Returns:
        Resolved cache directory path
    """
    if cache_dir is None:
        return None
    resolved = Path(cache_dir)
    if cache_key:
        resolved = resolved / cache_key
    return resolved


FEATURE_CACHE_VERSION = 2


def _cache_metadata(
    *, 
    df: pd.DataFrame, 
    fit: bool, 
    **kwargs
) -> dict[str, Any]:
    """Generate cache metadata.
    
    Args:
        df: Input DataFrame
        fit: Whether fitting transformers
        **kwargs: Additional parameters
        
    Returns:
        Metadata dictionary
    """
    return {
        "cache_version": FEATURE_CACHE_VERSION,
        "fit": bool(fit),
        "data_fingerprint": _dataframe_fingerprint(df),
        "parameters": kwargs,
    }


def _load_cached_feature_result(
    cache_path: Path | None,
    metadata: dict[str, Any]
) -> tuple[sparse.csr_matrix, list[str], dict[str, Any]] | None:
    """Load cached feature result matrices.

    Args:
        cache_path: Cache directory path
        metadata: Expected metadata

    Returns:
        Tuple of (matrix, feature_names, metadata) or None if not found
    """
    if cache_path is None:
        return None
    metadata_path = cache_path / "metadata.json"
    matrix_path = cache_path / "matrix.npz"
    names_path = cache_path / "names.json"
    if not metadata_path.exists() or not matrix_path.exists() or not names_path.exists():
        return None
    try:
        cached_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if cached_metadata != metadata:
        return None
    try:
        matrix = sparse.load_npz(matrix_path)
        names = json.loads(names_path.read_text(encoding="utf-8"))
        return matrix, names, cached_metadata
    except Exception:
        return None


def _save_cached_feature_result(
    cache_path: Path | None,
    metadata: dict[str, Any],
    result: FeatureResult
) -> None:
    """Save feature result to cache (only serializable parts).

    Args:
        cache_path: Cache directory path
        metadata: Metadata to save
        result: FeatureResult to save
    """
    if cache_path is None:
        return
    cache_path.mkdir(parents=True, exist_ok=True)
    metadata_path = cache_path / "metadata.json"
    matrix_path = cache_path / "matrix.npz"
    names_path = cache_path / "names.json"
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if sparse.issparse(result.matrix):
        sparse.save_npz(matrix_path, result.matrix)
    else:
        sparse.csr_matrix(result.matrix).toarray()
    names_path.write_text(
        json.dumps(result.feature_names, ensure_ascii=False),
        encoding="utf-8",
    )
