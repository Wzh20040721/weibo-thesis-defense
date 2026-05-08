from __future__ import annotations

from pathlib import Path


def ensure_artifact_layout(root: Path) -> dict[str, Path]:
    root = Path(root)
    tables_dir = root / "tables"
    figures_dir = root / "figures"
    logs_dir = root / "logs"
    artifacts_dir = root / "artifacts"

    for path in (root, tables_dir, figures_dir, logs_dir, artifacts_dir):
        path.mkdir(parents=True, exist_ok=True)

    return {
        "root_dir": root,
        "tables_dir": tables_dir,
        "figures_dir": figures_dir,
        "logs_dir": logs_dir,
        "artifacts_dir": artifacts_dir,
    }


__all__ = ["ensure_artifact_layout"]
