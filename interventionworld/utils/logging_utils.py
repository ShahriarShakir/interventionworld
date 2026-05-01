"""Structured logging utilities for InterventionWorld.

Provides consistent logging across all scripts with structured JSON
metadata output for reproducibility.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from loguru import logger


def setup_logging(
    log_dir: Optional[str | Path] = None,
    level: str = "INFO",
    name: str = "interventionworld",
) -> None:
    """Configure loguru for structured logging.

    Args:
        log_dir: Directory for log files. If None, log to stderr only.
        level: Minimum log level.
        name: Name prefix for log files.
    """
    logger.remove()  # Remove default handler
    logger.add(
        sys.stderr,
        level=level,
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | {message}",
    )

    if log_dir is not None:
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        log_file = log_dir / f"{name}_{timestamp}.log"
        logger.add(
            str(log_file),
            level=level,
            format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | {message}",
            rotation="100 MB",
        )


def save_run_metadata(
    output_dir: str | Path,
    metadata: Dict[str, Any],
    filename: str = "run_metadata.json",
) -> Path:
    """Save experiment metadata as JSON.

    Args:
        output_dir: Directory to save metadata in.
        metadata: Dictionary of metadata to save.
        filename: Name of the metadata file.

    Returns:
        Path to the saved metadata file.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / filename

    metadata["saved_at"] = datetime.now(timezone.utc).isoformat()

    with open(path, "w") as f:
        json.dump(metadata, f, indent=2, default=str)

    logger.info(f"Saved metadata to {path}")
    return path


def load_run_metadata(path: str | Path) -> Dict[str, Any]:
    """Load experiment metadata from JSON.

    Args:
        path: Path to the metadata JSON file.

    Returns:
        Parsed metadata dictionary.
    """
    with open(path, "r") as f:
        return json.load(f)
