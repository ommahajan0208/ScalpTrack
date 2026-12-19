import json

import numpy as np
import pytest

from scalptrack.stereo_capture import (
    CALIBRATION_SCHEMA_VERSION,
    PAIR_SCHEMA_VERSION,
    save_json,
    validate_calibration_artifact,
    validate_known_object_depth,
    validate_pair_record,
)


def test_pair_metadata_gate_requires_synchronization_and_calibration():
    record = {
        "schema_version": PAIR_SCHEMA_VERSION,
        "pair_id": "p1",
        "session_id": "s1",
        "capture_timestamp_utc": "2026-12-19T00:00:00Z",
        "left_file": "left.png",
        "right_file": "right.png",
        "calibration_id": "c1",
        "baseline_mm": 60,
        "sync_delta_ms": 25,
        "same_static_region_confirmed": True,
    }
    assert any("sync_delta_ms" in p for p in validate_pair_record(record))


def test_known_object_validation_passes_and_fails():
    result = {"depth": np.full((4, 4), 100.0), "depth_unit": "mm"}
    assert validate_known_object_depth(result, 105, tolerance=0.10)["status"] == "pass"
    assert validate_known_object_depth(result, 130, tolerance=0.10)["status"] == "fail"


def test_calibration_artifact_schema():
    calibration = {
        "schema_version": CALIBRATION_SCHEMA_VERSION,
        "calibration_id": "c1", "K1": np.eye(3), "D1": np.zeros(5),
        "K2": np.eye(3), "D2": np.zeros(5), "R": np.eye(3), "T": [60, 0, 0],
        "units": "mm",
    }
    assert validate_calibration_artifact(calibration) == []


def test_save_json_converts_numpy(tmp_path):
    path = save_json({"matrix": np.eye(2)}, tmp_path / "calibration.json")
    assert json.loads(path.read_text())["matrix"] == [[1.0, 0.0], [0.0, 1.0]]
