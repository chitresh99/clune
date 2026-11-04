"""Filesystem locations shared by every stage."""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def data_dir() -> Path:
    """Root data directory; override with CLUNE_DATA_DIR."""
    override = os.environ.get("CLUNE_DATA_DIR")
    return Path(override).resolve() if override else REPO_ROOT / "data"


def manifest_csv() -> Path:
    return data_dir() / "manifest.csv"


def resolved_manifest() -> Path:
    return data_dir() / "manifest.resolved.json"


def raw_pdf_dir() -> Path:
    return data_dir() / "raw" / "pdf"


def raw_src_dir() -> Path:
    return data_dir() / "raw" / "src"


def download_log() -> Path:
    return data_dir() / "raw" / "download_log.jsonl"


def parsed_dir() -> Path:
    return data_dir() / "parsed"


def located_dir() -> Path:
    return data_dir() / "located"
