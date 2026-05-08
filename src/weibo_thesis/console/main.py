#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Entry point to start the experiment control API server.

Usage:
    python -m weibo_thesis.console.main
    uvicorn weibo_thesis.console.api:app --host 0.0.0.0 --port 8000
"""

import sys
from pathlib import Path

# Add project root to path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

import uvicorn

if __name__ == "__main__":
    uvicorn.run(
        "weibo_thesis.console.api:app",
        host="0.0.0.0",
        port=8001,
        reload=False,
        log_level="info",
    )
