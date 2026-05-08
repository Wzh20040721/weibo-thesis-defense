"""FastAPI application for experiment control system.

This module provides the REST API for:
- Configuration management
- Experiment run control
- Results viewing
- Cache management
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse

# Add src to path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from weibo_thesis.config.loader import ExperimentConfig
from weibo_thesis.console.models import (
    CacheEntry,
    CacheInfo,
    ConfigContent,
    ConfigCreateRequest,
    ConfigInfo,
    ConfigUpdateRequest,
    ErrorResponse,
    MessageResponse,
    PhaseProgress,
    ResultDetail,
    ResultInfo,
    RunInfoResponse,
    RunLogResponse,
    RunStatusResponse,
    StartRunRequest,
)
from weibo_thesis.console.run_manager import get_run_manager

# Create FastAPI app
app = FastAPI(
    title="Experiment Control API",
    description="API for controlling ML experiments",
    version="1.0.0",
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Constants
CONFIGS_DIR = ROOT / "configs" / "experiments"
RESULTS_DIR = ROOT / "experiments" / "results"
CACHE_DIR = ROOT / "data" / "cache"
LOGS_DIR = ROOT / "experiments" / "logs"


# ==================== Health Check ====================

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}


# ==================== Config Management ====================

@app.get("/api/configs", response_model=list[ConfigInfo])
async def list_configs():
    """List all available configuration files."""
    if not CONFIGS_DIR.exists():
        return []

    configs = []
    for yaml_file in CONFIGS_DIR.glob("*.yaml"):
        try:
            config = ExperimentConfig.from_yaml(yaml_file)
            configs.append(ConfigInfo(
                name=yaml_file.stem,
                path=str(yaml_file),
                experiment_name=config.experiment_name,
                experiment_version=config.experiment_version,
                description=config.description,
            ))
        except Exception as e:
            # Include basic info even if full config fails
            configs.append(ConfigInfo(
                name=yaml_file.stem,
                path=str(yaml_file),
                experiment_name=yaml_file.stem,
                experiment_version="unknown",
                description="",
            ))

    return configs


@app.get("/api/configs/{name}", response_model=ConfigContent)
async def get_config(name: str):
    """Get the full content of a configuration file."""
    yaml_path = CONFIGS_DIR / f"{name}.yaml"

    if not yaml_path.exists():
        raise HTTPException(status_code=404, detail=f"Config '{name}' not found")

    try:
        content = yaml_path.read_text(encoding='utf-8')
        data = yaml.safe_load(content) or {}

        return ConfigContent(
            name=name,
            path=str(yaml_path),
            content=data,
            raw_yaml=content,
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to parse config: {str(e)}")


@app.post("/api/configs", response_model=ConfigInfo)
async def create_config(request: ConfigCreateRequest):
    """Create a new configuration file."""
    name = request.name
    if not name.endswith(".yaml"):
        name = f"{name}.yaml"

    yaml_path = CONFIGS_DIR / name

    if yaml_path.exists():
        raise HTTPException(status_code=400, detail=f"Config '{name}' already exists")

    try:
        # Validate the config by creating ExperimentConfig
        config = ExperimentConfig._from_dict(request.content)
        config.experiment_name = request.content.get("experiment_name", name.replace(".yaml", ""))

        # Save to file
        yaml_path.parent.mkdir(parents=True, exist_ok=True)
        with open(yaml_path, 'w', encoding='utf-8') as f:
            yaml.dump(request.content, f, allow_unicode=True, default_flow_style=False)

        return ConfigInfo(
            name=yaml_path.stem,
            path=str(yaml_path),
            experiment_name=config.experiment_name,
            experiment_version=config.experiment_version,
            description=config.description,
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to create config: {str(e)}")


@app.put("/api/configs/{name}", response_model=ConfigInfo)
async def update_config(name: str, request: ConfigUpdateRequest):
    """Update an existing configuration file."""
    yaml_path = CONFIGS_DIR / f"{name}.yaml"

    if not yaml_path.exists():
        raise HTTPException(status_code=404, detail=f"Config '{name}' not found")

    try:
        # Validate the config
        config = ExperimentConfig._from_dict(request.content)

        # Save to file
        with open(yaml_path, 'w', encoding='utf-8') as f:
            yaml.dump(request.content, f, allow_unicode=True, default_flow_style=False)

        return ConfigInfo(
            name=yaml_path.stem,
            path=str(yaml_path),
            experiment_name=config.experiment_name,
            experiment_version=config.experiment_version,
            description=config.description,
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to update config: {str(e)}")


# ==================== Experiment Runs ====================

@app.post("/api/runs/start", response_model=RunInfoResponse)
async def start_run(request: StartRunRequest):
    """Start a new experiment run."""
    # Validate config exists
    config_path = CONFIGS_DIR / f"{request.config_name}.yaml"
    if not config_path.exists():
        raise HTTPException(status_code=404, detail=f"Config '{request.config_name}' not found")

    # Start the run
    run_manager = get_run_manager()
    run_info = run_manager.start_run(
        config_name=request.config_name,
        run_type=request.run_type,
        include_models=request.include_models,
    )

    return RunInfoResponse(
        run_id=run_info.run_id,
        config_name=run_info.config_name,
        run_type=run_info.run_type,
        status=run_info.status,
        current_phase=run_info.current_phase,
        start_time=run_info.start_time,
        archive_path=str(run_info.archive_path) if run_info.archive_path else None,
    )


@app.get("/api/runs", response_model=list[RunInfoResponse])
async def list_runs():
    """List all experiment runs."""
    run_manager = get_run_manager()
    runs = run_manager.list_runs()

    return [
        RunInfoResponse(
            run_id=r.run_id,
            config_name=r.config_name,
            run_type=r.run_type,
            status=r.status,
            current_phase=r.current_phase,
            start_time=r.start_time,
            archive_path=str(r.archive_path) if r.archive_path else None,
        )
        for r in runs
    ]


@app.get("/api/runs/{run_id}/status", response_model=RunStatusResponse)
async def get_run_status(run_id: str):
    """Get the status and phase progress of a running experiment."""
    run_manager = get_run_manager()
    run_info = run_manager.get_run(run_id)

    if not run_info:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")

    # Try to parse phase progress from logs
    _update_phase_progress_from_logs(run_manager, run_id)

    return RunStatusResponse(
        run_id=run_info.run_id,
        config_name=run_info.config_name,
        run_type=run_info.run_type,
        status=run_info.status,
        current_phase=run_info.current_phase,
        phase_progress=[
            PhaseProgress(
                phase=p.phase,
                status=p.status,
                message=p.message,
            )
            for p in run_info.phase_progress
        ],
        start_time=run_info.start_time,
        elapsed_seconds=run_manager.get_elapsed_seconds(run_id),
        error=run_info.error,
    )


@app.get("/api/runs/{run_id}/logs", response_model=RunLogResponse)
async def get_run_logs(run_id: str, offset: int = Query(default=0, ge=0)):
    """Get log entries for a run."""
    run_manager = get_run_manager()
    run_info = run_manager.get_run(run_id)

    if not run_info:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")

    logs, total = run_manager.get_logs(run_id, offset)

    return RunLogResponse(
        run_id=run_id,
        logs=logs,
        total_lines=total,
    )


def _update_phase_progress_from_logs(run_manager, run_id: str):
    """Update phase progress by parsing log entries."""
    run_info = run_manager.get_run(run_id)
    if not run_info:
        return

    # Parse logs to detect phases
    log_lines, _ = run_manager.get_logs(run_id)

    phase_keywords = {
        "loading": ["Loading data", "Loaded"],
        "labeling": ["Building labels", "Labels built"],
        "splitting": ["Splitting data", "Data split"],
        "features": ["Building features", "Features built"],
        "training": ["Training model", "Model training completed"],
        "evaluating": ["Evaluating model"],
        "archiving": ["Archiving", "finalize"],
        "done": ["completed successfully"],
    }

    current_phase_idx = 0
    for line in log_lines:
        line_lower = line.lower()
        for i, phase_name in enumerate(phase_keywords.keys()):
            if any(kw.lower() in line_lower for kw in phase_keywords[phase_name]):
                if i >= current_phase_idx:
                    current_phase_idx = i
                    # Mark previous phases as completed
                    for j in range(i):
                        if run_info.phase_progress[j].status == "pending":
                            run_info.phase_progress[j].status = "completed"
                    # Mark current as running
                    if run_info.phase_progress[i].status == "pending":
                        run_info.phase_progress[i].status = "running"

    # Update current phase
    if run_info.status == "running":
        run_info.current_phase = run_info.phase_progress[current_phase_idx].phase


# ==================== Results ====================

@app.get("/api/results", response_model=list[ResultInfo])
async def list_results():
    """List all archived experiment results."""
    if not RESULTS_DIR.exists():
        return []

    results = []
    for result_dir in RESULTS_DIR.rglob("*"):
        if result_dir.is_dir() and (result_dir / "metadata.json").exists():
            try:
                metadata = json.loads((result_dir / "metadata.json").read_text(encoding='utf-8'))

                # Extract metrics if available
                metrics = None
                metrics_file = result_dir / "metrics" / "evaluation_metrics.csv"
                if metrics_file.exists():
                    import pandas as pd
                    df = pd.read_csv(metrics_file)
                    if not df.empty:
                        metrics = {col: float(val) for col, val in df.iloc[0].items() if col.startswith("test_")}

                # Load config if available
                config = None
                config_file = result_dir / "configs" / "experiment_config.yaml"
                if config_file.exists():
                    config = yaml.safe_load(config_file.read_text(encoding='utf-8'))

                results.append(ResultInfo(
                    path=str(result_dir),
                    name=result_dir.name,
                    experiment_name=metadata.get("experiment_name", result_dir.name),
                    run_id=metadata.get("run_id", ""),
                    elapsed_seconds=metadata.get("elapsed_seconds"),
                    metrics=metrics,
                    config=config,
                ))
            except Exception:
                # Include basic info even if parsing fails
                results.append(ResultInfo(
                    path=str(result_dir),
                    name=result_dir.name,
                    experiment_name=result_dir.name,
                    run_id="",
                    elapsed_seconds=None,
                    metrics=None,
                    config=None,
                ))

    return sorted(results, key=lambda x: x.path, reverse=True)


@app.get("/api/results/{path:path}", response_model=ResultDetail)
async def get_result_detail(path: str):
    """Get detailed information about a specific result."""
    result_path = ROOT / path

    if not result_path.exists():
        raise HTTPException(status_code=404, detail=f"Result path '{path}' not found")

    if not result_path.is_dir():
        raise HTTPException(status_code=400, detail="Path is not a directory")

    metadata_path = result_path / "metadata.json"
    if not metadata_path.exists():
        raise HTTPException(status_code=404, detail="Not a valid result directory (no metadata.json)")

    try:
        metadata = json.loads(metadata_path.read_text(encoding='utf-8'))

        # Load config
        config = None
        config_file = result_path / "configs" / "experiment_config.yaml"
        if config_file.exists():
            config = yaml.safe_load(config_file.read_text(encoding='utf-8'))

        # Load metrics
        metrics = None
        metrics_file = result_path / "metrics" / "evaluation_metrics.csv"
        if metrics_file.exists():
            import pandas as pd
            df = pd.read_csv(metrics_file)
            if not df.empty:
                metrics = df.to_dict(orient='records')

        # Load logs
        logs = None
        log_file = result_path / "logs" / "experiment_log.txt"
        if log_file.exists():
            logs = log_file.read_text(encoding='utf-8').split('\n')

        return ResultDetail(
            path=str(result_path),
            metadata=metadata,
            config=config,
            metrics=metrics,
            logs=logs,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to read result: {str(e)}")


# ==================== Cache ====================

@app.get("/api/cache", response_model=CacheInfo)
async def get_cache_info():
    """Get information about the cache directory."""
    if not CACHE_DIR.exists():
        return CacheInfo(
            cache_dir=str(CACHE_DIR),
            entries=[],
            total_size_mb=None,
        )

    entries = []
    total_size = 0

    for entry in CACHE_DIR.rglob("*"):
        if entry.is_file():
            size = entry.stat().st_size
            total_size += size
            entries.append(CacheEntry(
                path=str(entry.relative_to(CACHE_DIR)),
                name=entry.name,
                size_mb=size / (1024 * 1024),
            ))

    return CacheInfo(
        cache_dir=str(CACHE_DIR),
        entries=entries,
        total_size_mb=total_size / (1024 * 1024),
    )


@app.delete("/api/cache")
async def clear_cache():
    """Clear all cache files."""
    if not CACHE_DIR.exists():
        return MessageResponse(message="Cache directory does not exist", success=True)

    count = 0
    for entry in CACHE_DIR.rglob("*"):
        if entry.is_file():
            try:
                entry.unlink()
                count += 1
            except Exception:
                pass

    return MessageResponse(message=f"Cleared {count} cache files", success=True)


@app.post("/api/files/open-directory")
async def open_directory(path: str):
    """Open a directory in the file explorer."""
    import subprocess
    import os

    try:
        # Resolve the path
        target_path = Path(path)
        if not target_path.exists():
            raise HTTPException(status_code=404, detail=f"Path does not exist: {path}")

        if not target_path.is_dir():
            raise HTTPException(status_code=400, detail=f"Path is not a directory: {path}")

        # Open directory using platform-specific command
        if os.name == 'nt':  # Windows
            subprocess.Popen(['explorer', str(target_path)])
        elif os.name == 'posix':  # macOS/Linux
            if os.uname().sysname == 'Darwin':  # macOS
                subprocess.Popen(['open', str(target_path)])
            else:  # Linux
                subprocess.Popen(['xdg-open', str(target_path)])

        return MessageResponse(message=f"Opened directory: {path}", success=True)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to open directory: {str(e)}")


@app.get("/api/files/list")
async def list_files(path: str = Query(..., description="Directory path to list")):
    """List files in a directory."""
    try:
        target_path = ROOT / path

        if not target_path.exists():
            return {"files": [], "exists": False}

        if not target_path.is_dir():
            raise HTTPException(status_code=400, detail="Path is not a directory")

        files = []
        for item in target_path.iterdir():
            files.append({
                "name": item.name,
                "path": str(item.relative_to(ROOT)),
                "is_file": item.is_file(),
                "size": item.stat().st_size if item.is_file() else None,
            })

        return {"files": files, "exists": True}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to list files: {str(e)}")


@app.get("/api/files/read")
async def read_file(path: str = Query(..., description="File path to read")):
    """Read and return a file (for images, logs, etc.)."""
    from fastapi.responses import FileResponse

    try:
        file_path = ROOT / path

        if not file_path.exists():
            raise HTTPException(status_code=404, detail=f"File not found: {path}")

        if not file_path.is_file():
            raise HTTPException(status_code=400, detail="Path is not a file")

        # Determine media type based on extension
        suffix = file_path.suffix.lower()
        media_types = {
            '.png': 'image/png',
            '.jpg': 'image/jpeg',
            '.jpeg': 'image/jpeg',
            '.gif': 'image/gif',
            '.svg': 'image/svg+xml',
            '.csv': 'text/csv',
            '.txt': 'text/plain',
            '.json': 'application/json',
            '.yaml': 'text/yaml',
            '.yml': 'text/yaml',
        }
        media_type = media_types.get(suffix, 'application/octet-stream')

        return FileResponse(
            path=str(file_path),
            media_type=media_type,
            filename=file_path.name,
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to read file: {str(e)}")


# ==================== Main ====================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
