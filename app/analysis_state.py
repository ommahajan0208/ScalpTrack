"""Session-local analysis identity, independent of upload filenames and Streamlit."""

from __future__ import annotations

import hashlib
import json
from collections.abc import MutableMapping


def make_analysis_key(
    source_bytes: bytes,
    roi_xyxy,
    model_artifact_sha256: str,
    preprocessing_version: str,
    policy_id: str,
) -> str:
    """Hash length-delimited content and inference settings; filenames are display text only."""
    digest = hashlib.sha256()
    fields = (
        b"scalptrack-analysis.v1",
        source_bytes,
        json.dumps(roi_xyxy, separators=(",", ":")).encode("utf-8"),
        model_artifact_sha256.encode("utf-8"),
        preprocessing_version.encode("utf-8"),
        policy_id.encode("utf-8"),
    )
    for value in fields:
        digest.update(len(value).to_bytes(8, "big"))
        digest.update(value)
    return digest.hexdigest()


def invalidate_analysis(state: MutableMapping) -> None:
    """Discard analysis state, including keys left by older app versions."""
    for key in ("analysis", "analysis_key", "analysis_name"):
        state.pop(key, None)


def current_analysis(state: MutableMapping, analysis_key: str | None):
    """Return only results for the current input, clearing missing or mismatched identity."""
    record = state.get("analysis")
    if analysis_key is None or not record or record.get("analysis_key") != analysis_key:
        invalidate_analysis(state)
        return None
    return record["value"]
