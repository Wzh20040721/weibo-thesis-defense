"""Pydantic models for API request/response."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


# Config management models
class ConfigInfo(BaseModel):
    """Information about a config file."""
    name: str = Field(description="Config file name (without extension)")
    path: str = Field(description="Full path to config file")
    experiment_name: str = Field(description="Experiment name from config")
    experiment_version: str = Field(description="Experiment version")
    description: str = Field(default="", description="Experiment description")


class ConfigContent(BaseModel):
    """Full config content."""
    name: str
    path: str
    content: dict[str, Any]
    raw_yaml: str


class ConfigCreateRequest(BaseModel):
    """Request to create a new config."""
    name: str = Field(description="Config name (without .yaml extension)")
    content: dict[str, Any] = Field(description="Config content as dictionary")


class ConfigUpdateRequest(BaseModel):
    """Request to update an existing config."""
    content: dict[str, Any] = Field(description="Updated config content")


# Run management models
class StartRunRequest(BaseModel):
    """Request to start an experiment run."""
    config_name: str = Field(description="Name of config to use (without .yaml)")
    run_type: str = Field(
        default="single",
        description="Run type: 'single' for single experiment, 'suite' for model suite"
    )
    include_models: list[str] | None = Field(
        default=None,
        description="For suite runs: list of model IDs to include (e.g., ['A', 'B', 'C'])"
    )


class PhaseProgress(BaseModel):
    """Progress of a single phase."""
    phase: str = Field(description="Phase name")
    status: str = Field(description="Phase status: pending, running, completed, failed")
    message: str | None = Field(default=None, description="Current activity message")


class RunStatusResponse(BaseModel):
    """Status of a running experiment."""
    run_id: str
    config_name: str
    run_type: str
    status: str = Field(description="Overall status: pending, running, completed, failed")
    current_phase: str = Field(description="Current phase name")
    phase_progress: list[PhaseProgress]
    start_time: datetime | None
    elapsed_seconds: float | None = Field(default=None, description="Elapsed time in seconds")
    error: str | None = Field(default=None, description="Error message if failed")


class RunInfoResponse(BaseModel):
    """Basic info about a run."""
    run_id: str
    config_name: str
    run_type: str
    status: str
    current_phase: str
    start_time: datetime | None
    archive_path: str | None = Field(default=None, description="Path to archived results")


class RunLogResponse(BaseModel):
    """Log entries for a run."""
    run_id: str
    logs: list[str] = Field(default_factory=list)
    total_lines: int = 0


# Results models
class ResultInfo(BaseModel):
    """Information about an archived result."""
    path: str = Field(description="Path to the result directory")
    name: str = Field(description="Result name")
    experiment_name: str = Field(description="Experiment name")
    run_id: str = Field(description="Run ID")
    elapsed_seconds: float | None = Field(default=None)
    metrics: dict[str, float] | None = Field(default=None)
    config: dict[str, Any] | None = Field(default=None)


class ResultDetail(BaseModel):
    """Detailed view of a result."""
    path: str
    metadata: dict[str, Any]
    config: dict[str, Any] | None
    metrics: list[dict[str, Any]] | None
    logs: list[str] | None


# Cache models
class CacheEntry(BaseModel):
    """A cache directory entry."""
    path: str
    name: str
    size_mb: float | None = None


class CacheInfo(BaseModel):
    """Cache directory information."""
    cache_dir: str
    entries: list[CacheEntry]
    total_size_mb: float | None = None


# Generic responses
class MessageResponse(BaseModel):
    """Simple message response."""
    message: str
    success: bool = True


class ErrorResponse(BaseModel):
    """Error response."""
    error: str
    detail: str | None = None
