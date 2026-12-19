"""Compatibility failures must be caught before a bundle reaches inference."""

import copy
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from scalptrack import deep


def test_missing_and_corrupt_weights_fail_before_loading_torch(tmp_path):
    asset = tmp_path / "weights.pth"
    with pytest.raises(deep.WeightAssetError, match="missing"):
        deep.Backbone(asset, "0" * 64)
    asset.write_bytes(b"corrupt")
    with pytest.raises(deep.WeightAssetError, match="checksum mismatch"):
        deep.Backbone(asset, "0" * 64)
    with pytest.raises(deep.WeightAssetError, match="full 64-character"):
        deep.Backbone(asset, "")


@pytest.fixture
def valid_bundle(monkeypatch, cfg):
    runtime = {"torch": "test", "torchvision": "test", "backbone": deep.BACKBONE}
    monkeypatch.setattr(deep, "runtime_compatibility", lambda: runtime)
    classes = [f"condition_{i}" for i in range(10)]
    return {
        "bundle_version": "3.0",
        "model_id": "fixture",
        "model_type": "frozen_mobilenetv2_linear_head",
        "backbone": deep.BACKBONE,
        "classes": classes,
        "model": SimpleNamespace(classes_=classes),
        "match_scorer": SimpleNamespace(classes=classes, match_classes=classes),
        "deep_runtime": runtime,
        "config_hash": deep.config_hash(cfg),
        "dataset": {"source": "fixture", "version": "1"},
        "split_hash": "fixture",
        "preprocessing_version": deep.PREPROCESSING_VERSION,
        "threshold_calibration": {"method": "validation_quantile"},
        "training_timestamp": "fixture",
        "expected_input_format": {"color_order": "RGB", "dtype": "uint8", "shape": ["H", "W", 3]},
        "condition_thresholds": dict.fromkeys(classes, 0.1),
        "match_level": 0.1,
        "ood_similarity_threshold": 0.5,
        "healthy_threshold": 0.5,
    }


def test_contract_accepts_valid_bundle_and_rejects_changed_config(valid_bundle, cfg):
    deep.validate_bundle(valid_bundle, cfg)
    changed = copy.deepcopy(cfg)
    changed["deep"]["weights_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="configuration hash"):
        deep.validate_bundle(valid_bundle, changed)


@pytest.mark.parametrize(
    "key,value,error",
    [
        ("bundle_version", "2.0", "bundle version"),
        ("preprocessing_version", "old", "preprocessing"),
        ("backbone", "other", "backbone"),
        ("condition_thresholds", {}, "every calibrated condition"),
        ("deep_runtime", {}, "runtime"),
        ("classes", ["wrong"], "class order"),
        ("expected_input_format", {}, "input format"),
    ],
)
def test_contract_rejects_incompatible_bundle(valid_bundle, key, value, error):
    valid_bundle[key] = value
    with pytest.raises(ValueError, match=error):
        deep.validate_bundle(valid_bundle)


def test_config_hash_is_portable_between_checkouts(cfg):
    moved = {**cfg, "root": "D:/other", "config_path": "D:/other/configs/default.yaml"}
    assert deep.config_hash(moved) == deep.config_hash(cfg)


def test_threshold_report_covers_each_condition():
    classes = [f"condition_{i}" for i in range(10)]
    labels = np.repeat(classes, 3)
    scores = np.full((30, 10), 0.01)
    for j in range(10):
        scores[j * 3 : j * 3 + 3, j] = [0.2 + j * 0.01, 0.6, 0.9]
    thresholds, report = deep.calibrate_condition_thresholds(scores, labels, classes, 0.95)
    assert set(thresholds) == set(classes)
    for row in report.values():
        assert row["recall"] >= 0.95
        assert row["precision"] == 1.0
        assert row["false_positive_rate"] == 0.0


def test_editable_install_imports_outside_checkout(tmp_path):
    result = subprocess.run(
        [sys.executable, "-c", "import scalptrack; import torch, torchvision, streamlit"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.integration
def test_real_bundle_runs_offline(cfg, monkeypatch, tmp_path):
    import importlib.util
    import socket
    from pathlib import Path

    root = Path(cfg["root"])
    spec = importlib.util.spec_from_file_location("runtime_engine_test", root / "app/engine.py")
    engine = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = engine
    spec.loader.exec_module(engine)

    def no_network(*args, **kwargs):
        raise AssertionError("Inference attempted network access")

    monkeypatch.setattr(socket.socket, "connect", no_network)
    resources = engine.load_resources()
    assert resources.model_error is None, resources.model_error
    image = next(iter(engine.sample_images(resources).values()))
    rgb = engine.decode_upload(image.read_bytes())
    result = engine.analyze(rgb, resources)
    assert result["result"]["classification"]["model_id"] == resources.bundle["model_id"]
    assert len(result["result"]["classification"]["class_scores"]) == 10
    import json

    cli = subprocess.run(
        [
            sys.executable,
            str(root / "scripts/run_pipeline.py"),
            "--image",
            str(image),
            "--out",
            str(tmp_path / "cli"),
        ],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert cli.returncode == 0, cli.stderr
    exported = json.loads(next((tmp_path / "cli").glob("*.json")).read_text())
    app_classification = result["result"]["classification"]
    assert exported["classification"]["model_id"] == app_classification["model_id"]
    assert exported["classification"]["predicted_label"] == app_classification["predicted_label"]
    assert exported["classification"]["class_scores"] == app_classification["class_scores"]


@pytest.mark.integration
def test_streamlit_starts_with_local_bundle(cfg, monkeypatch):
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    app_dir = Path(cfg["root"]) / "app"
    monkeypatch.syspath_prepend(str(app_dir))
    app = AppTest.from_file(str(app_dir / "streamlit_app.py")).run(timeout=120)
    assert not app.exception
    assert not any("The analysis model is not available" in node.value for node in app.markdown)
