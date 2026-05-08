"""Run manager for tracking experiment executions."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

# Add src to path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from weibo_thesis.output.archive import ExperimentArchive


# Experiment phases in order
EXPERIMENT_PHASES = [
    "loading",
    "labeling",
    "splitting",
    "features",
    "training",
    "evaluating",
    "archiving",
    "done",
]

MODEL_SUITE_PHASES = [
    "loading",
    "labeling",
    "splitting",
    "features",
    "training",
    "evaluating",
    "archiving",
    "done",
]


@dataclass
class PhaseProgress:
    """Progress of a single phase."""
    phase: str
    status: str = "pending"  # pending, running, completed, failed
    message: str | None = None


@dataclass
class RunInfo:
    """Information about a running experiment."""
    run_id: str
    config_name: str
    run_type: str  # "single" or "suite"
    process: subprocess.Popen | None = None
    status: str = "pending"  # pending, running, completed, failed
    current_phase: str = "loading"
    phase_progress: list[PhaseProgress] = field(default_factory=list)
    start_time: datetime | None = None
    end_time: datetime | None = None
    archive_path: Path | None = None
    error: str | None = None
    logs: list[str] = field(default_factory=list)
    _log_file: Path | None = None
    _log_lines: list[str] = field(default_factory=list)
    _monitor_thread: threading.Thread | None = None

    def __post_init__(self):
        if not self.phase_progress:
            phases = MODEL_SUITE_PHASES if self.run_type == "suite" else EXPERIMENT_PHASES
            self.phase_progress = [
                PhaseProgress(phase=p) for p in phases
            ]


class RunManager:
    """Manages running experiments and tracks their state."""

    def __init__(self):
        self._runs: dict[str, RunInfo] = {}
        self._lock = threading.Lock()
        self._project_root = ROOT

    def start_run(
        self,
        config_name: str,
        run_type: str = "single",
        include_models: list[str] | None = None,
    ) -> RunInfo:
        """Start a new experiment run.

        Args:
            config_name: Name of the config (without .yaml)
            run_type: "single" or "suite"
            include_models: For suite runs, which models to include

        Returns:
            RunInfo object for the started run
        """
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

        # Create run info
        run_info = RunInfo(
            run_id=run_id,
            config_name=config_name,
            run_type=run_type,
        )

        with self._lock:
            self._runs[run_id] = run_info

        # Start the experiment in a subprocess
        run_info.status = "running"
        run_info.start_time = datetime.now()

        # Set up log file
        log_dir = self._project_root / "experiments" / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        run_info._log_file = log_dir / f"{run_id}.log"
        run_info._log_lines = []

        # Build command
        if run_type == "suite":
            cmd = [
                sys.executable,
                str(self._project_root / "src" / "scripts" / "run_model_suite.py"),
                "--single",
                f"model_{include_models[0]}" if include_models and len(include_models) == 1 else "--config",
                "full_suite" if not include_models else config_name,
            ]
            if include_models and len(include_models) > 1:
                cmd = [
                    sys.executable,
                    str(self._project_root / "src" / "scripts" / "run_model_suite.py"),
                    "--config",
                    config_name,
                    "--models",
                ] + include_models
        else:
            cmd = [
                sys.executable,
                str(self._project_root / "src" / "scripts" / "run_experiment.py"),
                "--config",
                str(self._project_root / "configs" / "experiments" / f"{config_name}.yaml"),
            ]

        # Start subprocess
        log_fh = open(run_info._log_file, 'w', encoding='utf-8')
        process = subprocess.Popen(
            cmd,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            cwd=str(self._project_root),
            env=os.environ.copy(),
        )
        run_info.process = process

        # Start log monitor thread
        run_info._monitor_thread = threading.Thread(
            target=self._monitor_run,
            args=(run_id,),
            daemon=True,
        )
        run_info._monitor_thread.start()

        return run_info

    def _monitor_run(self, run_id: str) -> None:
        """Monitor a running experiment and update its status."""
        with self._lock:
            run_info = self._runs.get(run_id)
            if not run_info:
                return

        if run_info.process is None:
            return

        # Wait for process to complete
        process = run_info.process
        try:
            returncode = process.wait()
        except Exception as e:
            with self._lock:
                if run_id in self._runs:
                    self._runs[run_id].error = str(e)
                    self._runs[run_id].status = "failed"
            return

        # Update status based on return code
        with self._lock:
            if run_id not in self._runs:
                return
            run_info = self._runs[run_id]

            if returncode == 0:
                run_info.status = "completed"
                run_info.current_phase = "done"
                # Update all phases to completed
                for phase in run_info.phase_progress:
                    phase.status = "completed"
            else:
                run_info.status = "failed"
                run_info.error = f"Process exited with code {returncode}"

            run_info.end_time = datetime.now()

            # Try to find archive path from logs
            run_info.archive_path = self._find_archive_path(run_id)

    def _find_archive_path(self, run_id: str) -> Path | None:
        """Find the archive path from log entries."""
        with self._lock:
            run_info = self._runs.get(run_id)
            if not run_info:
                return None

        log_file = run_info._log_file
        if log_file and log_file.exists():
            try:
                content = log_file.read_text(encoding='utf-8')
                for line in content.split('\n'):
                    if 'Results saved to:' in line or 'archive_path' in line.lower():
                        # Extract path from log line
                        parts = line.split('Results saved to:')
                        if len(parts) > 1:
                            path_str = parts[1].strip()
                            return Path(path_str)
            except Exception:
                pass

        # Default archive path pattern
        return self._project_root / "experiments" / "results"

    def get_run(self, run_id: str) -> RunInfo | None:
        """Get run info by ID."""
        with self._lock:
            return self._runs.get(run_id)

    def list_runs(self) -> list[RunInfo]:
        """List all runs."""
        with self._lock:
            return list(self._runs.values())

    def get_logs(self, run_id: str, offset: int = 0) -> tuple[list[str], int]:
        """Get log entries for a run.

        Returns:
            Tuple of (log_lines, total_lines)
        """
        with self._lock:
            run_info = self._runs.get(run_id)
            if not run_info:
                return [], 0

        log_file = run_info._log_file
        if log_file and log_file.exists():
            try:
                content = log_file.read_text(encoding='utf-8')
                lines = content.split('\n')
                return lines[offset:], len(lines)
            except Exception:
                pass

        return [], 0

    def update_phase(self, run_id: str, phase: str, status: str, message: str | None = None) -> None:
        """Update phase status (used when parsing logs)."""
        with self._lock:
            run_info = self._runs.get(run_id)
            if not run_info:
                return

            for p in run_info.phase_progress:
                if p.phase == phase:
                    p.status = status
                    p.message = message
                    if status == "running":
                        run_info.current_phase = phase
                    break

    def get_elapsed_seconds(self, run_id: str) -> float | None:
        """Get elapsed time in seconds for a run."""
        with self._lock:
            run_info = self._runs.get(run_id)
            if not run_info or not run_info.start_time:
                return None

            end_time = run_info.end_time or datetime.now()
            return (end_time - run_info.start_time).total_seconds()


# Global run manager instance
_run_manager: RunManager | None = None


def get_run_manager() -> RunManager:
    """Get the global run manager instance."""
    global _run_manager
    if _run_manager is None:
        _run_manager = RunManager()
    return _run_manager
