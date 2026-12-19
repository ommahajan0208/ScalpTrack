"""Versioned cache metadata helpers used by dataset audits and embeddings."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

CACHE_VERSION = "1"


def image_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def metadata_path(cache_path: Path) -> Path:
    return cache_path.with_suffix(cache_path.suffix + ".meta.json")


def cache_metadata(*, preprocessing_version: str, backbone: str | None = None,
                   config_hash: str | None = None) -> dict:
    return {"cache_version": CACHE_VERSION, "preprocessing_version": preprocessing_version,
            "backbone": backbone, "config_hash": config_hash}


def is_compatible(cache_path: Path, expected: dict) -> bool:
    path = metadata_path(cache_path)
    if not cache_path.is_file() or not path.is_file():
        return False
    try:
        actual = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return actual == expected


def write_metadata(cache_path: Path, metadata: dict) -> None:
    target = metadata_path(cache_path)
    temporary = target.with_suffix('.pending.json')
    temporary.write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding='utf-8')
    temporary.replace(target)
