"""Contracts and tooling for collecting real calibrated stereo pairs.

This module deliberately keeps collection separate from :mod:`scalptrack.stereo`.
It creates auditable pair metadata, calibrates a fixed two-camera rig from a
checkerboard, and validates known-distance objects before scalp experiments.
No image is considered real stereo merely because two files exist.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .stereo import validate_calibration

PAIR_SCHEMA_VERSION = "stereo-pair.v1"
CALIBRATION_SCHEMA_VERSION = "stereo-calibration.v1"


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_value(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def create_pair_record(
    left_path: str | Path,
    right_path: str | Path,
    *,
    pair_id: str,
    calibration_id: str | None,
    session_id: str,
    capture_timestamp_utc: str,
    baseline_mm: float,
    sync_delta_ms: float,
    same_static_region_confirmed: bool = True,
    provenance: str = "controlled_capture",
    notes: str = "",
) -> dict[str, Any]:
    """Create a provenance record for one synchronized left/right capture."""
    left, right = Path(left_path), Path(right_path)
    if not left.is_file() or not right.is_file():
        raise FileNotFoundError("Both left_path and right_path must point to image files")
    if baseline_mm <= 0:
        raise ValueError("baseline_mm must be positive")
    if sync_delta_ms < 0:
        raise ValueError("sync_delta_ms cannot be negative")
    return {
        "schema_version": PAIR_SCHEMA_VERSION,
        "pair_id": pair_id,
        "session_id": session_id,
        "capture_timestamp_utc": capture_timestamp_utc,
        "left_file": left.name,
        "right_file": right.name,
        "left_sha256": _sha256(left),
        "right_sha256": _sha256(right),
        "calibration_id": calibration_id,
        "baseline_mm": float(baseline_mm),
        "sync_delta_ms": float(sync_delta_ms),
        "same_static_region_confirmed": bool(same_static_region_confirmed),
        "provenance": provenance,
        "notes": notes,
    }


def validate_pair_record(record: dict[str, Any], *, max_sync_delta_ms: float = 20.0) -> list[str]:
    """Return every metadata problem that blocks real stereo processing."""
    required = (
        "schema_version", "pair_id", "session_id", "capture_timestamp_utc",
        "left_file", "right_file", "calibration_id", "baseline_mm", "sync_delta_ms",
        "same_static_region_confirmed",
    )
    problems = [f"missing '{key}'" for key in required if record.get(key) in (None, "")]
    if record.get("schema_version") != PAIR_SCHEMA_VERSION:
        problems.append(f"schema_version must be {PAIR_SCHEMA_VERSION}")
    if record.get("baseline_mm", 0) <= 0:
        problems.append("baseline_mm must be positive")
    if record.get("sync_delta_ms", max_sync_delta_ms + 1) > max_sync_delta_ms:
        problems.append(f"sync_delta_ms exceeds {max_sync_delta_ms:g} ms")
    if not record.get("same_static_region_confirmed", False):
        problems.append("same_static_region_confirmed is false")
    return problems


def save_json(data: dict[str, Any], path: str | Path) -> Path:
    """Write JSON with NumPy values converted and create parent directories."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(data, indent=2, default=_json_value) + "\n", encoding="utf-8")
    return target


def load_pair_record(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def calibrate_checkerboard(
    left_paths: list[str | Path],
    right_paths: list[str | Path],
    *,
    board_size: tuple[int, int],
    square_size: float,
    units: str = "mm",
    calibration_id: str = "",
    image_size: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Calibrate a fixed stereo rig from synchronized checkerboard image pairs.

    ``board_size`` is the number of inner corners (columns, rows). At least
    six usable views are required so a calibration is not accidentally made
    from one nearly-degenerate pose.
    """
    if len(left_paths) != len(right_paths) or len(left_paths) < 6:
        raise ValueError("Provide at least six left/right checkerboard pairs")
    if square_size <= 0:
        raise ValueError("square_size must be positive")
    cols, rows = board_size
    if cols < 2 or rows < 2:
        raise ValueError("board_size must contain at least 2 inner corners per dimension")
    pattern = np.zeros((cols * rows, 3), np.float32)
    pattern[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    pattern *= float(square_size)

    object_points: list[np.ndarray] = []
    corners_left: list[np.ndarray] = []
    corners_right: list[np.ndarray] = []
    used_pairs: list[str] = []
    detected_size: tuple[int, int] | None = image_size
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    for lp, rp in zip(left_paths, right_paths):
        left = cv2.imread(str(lp), cv2.IMREAD_GRAYSCALE)
        right = cv2.imread(str(rp), cv2.IMREAD_GRAYSCALE)
        if left is None or right is None or left.shape != right.shape:
            continue
        detected_size = detected_size or (left.shape[1], left.shape[0])
        ok_l, cl = cv2.findChessboardCorners(left, (cols, rows), flags)
        ok_r, cr = cv2.findChessboardCorners(right, (cols, rows), flags)
        if not (ok_l and ok_r):
            continue
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-3)
        cl = cv2.cornerSubPix(left, cl, (11, 11), (-1, -1), criteria)
        cr = cv2.cornerSubPix(right, cr, (11, 11), (-1, -1), criteria)
        object_points.append(pattern.copy())
        corners_left.append(cl)
        corners_right.append(cr)
        used_pairs.append(f"{Path(lp).name}|{Path(rp).name}")
    if len(used_pairs) < 6 or detected_size is None:
        raise ValueError(f"Only {len(used_pairs)} usable checkerboard pairs; need at least 6")

    rms_l, K1, D1, _, _ = cv2.calibrateCamera(object_points, corners_left, detected_size, None, None)
    rms_r, K2, D2, _, _ = cv2.calibrateCamera(object_points, corners_right, detected_size, None, None)
    rms, _, _, _, _, R, T, _, _ = cv2.stereoCalibrate(
        object_points, corners_left, corners_right, K1, D1, K2, D2, detected_size,
        flags=cv2.CALIB_FIX_INTRINSIC,
    )
    return {
        "schema_version": CALIBRATION_SCHEMA_VERSION,
        "calibration_id": calibration_id or f"checkerboard_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}",
        "method": "opencv_checkerboard_stereoCalibrate",
        "board_size_inner_corners": [cols, rows],
        "square_size": float(square_size),
        "units": units,
        "image_size": list(detected_size),
        "n_pairs_detected": len(used_pairs),
        "used_pairs": used_pairs,
        "rms_left": float(rms_l),
        "rms_right": float(rms_r),
        "rms_stereo": float(rms),
        "K1": K1.tolist(), "D1": D1.ravel().tolist(),
        "K2": K2.tolist(), "D2": D2.ravel().tolist(),
        "R": R.tolist(), "T": T.ravel().tolist(),
        "baseline_measured": float(np.linalg.norm(T)),
        "baseline_units": units,
        "rectified": False,
    }


def validate_known_object_depth(
    result: dict[str, Any], expected_depth: float, *, tolerance: float = 0.10
) -> dict[str, Any]:
    """Validate reconstructed depth against a known planar object's distance."""
    depth = np.asarray(result.get("depth")) if result.get("depth") is not None else np.array([])
    valid = np.isfinite(depth) & (depth > 0)
    measured = float(np.median(depth[valid])) if valid.any() else None
    relative_error = abs(measured - expected_depth) / expected_depth if measured is not None else None
    return {
        "status": "pass" if relative_error is not None and relative_error <= tolerance else "fail",
        "expected_depth": float(expected_depth),
        "measured_median_depth": measured,
        "relative_error": relative_error,
        "tolerance": float(tolerance),
        "valid_fraction": float(valid.mean()) if depth.size else 0.0,
        "depth_unit": result.get("depth_unit"),
    }


def validate_calibration_artifact(calibration: dict[str, Any]) -> list[str]:
    """Validate both the generic stereo contract and the capture artifact schema."""
    problems = validate_calibration(calibration)
    if calibration.get("schema_version") != CALIBRATION_SCHEMA_VERSION:
        problems.append(f"schema_version must be {CALIBRATION_SCHEMA_VERSION}")
    if not calibration.get("calibration_id"):
        problems.append("missing 'calibration_id'")
    if calibration.get("units") not in {"mm", "cm", "m"}:
        problems.append("units must be one of: mm, cm, m")
    return problems
