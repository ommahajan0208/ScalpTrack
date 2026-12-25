"""Baseline snapshots preserve saved evidence and refuse to overwrite it."""

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest


def test_snapshot_records_content_and_support_without_loading_model(tmp_path):
    from scalptrack.config import load_config

    spec = importlib.util.spec_from_file_location(
        "evaluate_reliability", Path(__file__).resolve().parents[1] / "scripts/evaluate_reliability.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cfg = load_config()
    cfg["root"] = str(tmp_path)
    source = cfg["datasets"]["primary"]
    model_dir = tmp_path / cfg["paths"]["models"] / source
    model_dir.mkdir(parents=True)
    # Deliberately not a joblib object: snapshotting must not load the model.
    bundle = model_dir / "deep_bundle.joblib"
    bundle.write_bytes(b"opaque model bytes")
    (model_dir / "deep_bundle.json").write_text(json.dumps({
        "preprocessing_version": "fixture-v1", "model_id": "fixture",
    }))
    metrics_dir = tmp_path / cfg["paths"]["results"] / "model_v2"
    metrics_dir.mkdir(parents=True)
    metrics_path = metrics_dir / "metrics.json"
    metrics_path.write_text('{"accuracy": 0.5}')
    manifests = tmp_path / cfg["paths"]["manifests"]
    manifests.mkdir(parents=True)
    (manifests / f"{source}_manifest.csv").write_text("original manifest")
    (manifests / f"{source}_splits_v2.csv").write_text(
        "image_id,canonical_label,split_v2,copy_group_v2\na,c,train,g1\nb,c,train,g1\nc,c,test,g2\n"
    )
    protocol = tmp_path / "protocol.md"
    protocol.write_bytes(b"Frozen experiment protocol\n")
    destination = tmp_path / "baseline"
    result = module.snapshot_baseline(cfg, destination, protocol)
    saved = json.loads(result.read_text())
    assert saved["artifacts"]["bundle"]["sha256"] == hashlib.sha256(bundle.read_bytes()).hexdigest()
    assert saved["image_counts"] == {"test": 1, "train": 2}
    assert saved["group_counts"] == {"test": 1, "train": 1}
    assert saved["per_class_group_counts"] == {"c": {"test": 1, "train": 1}}
    assert saved["saved_metrics"] == {"accuracy": 0.5}
    assert saved["preprocessing_version"] == "fixture-v1"
    assert (destination / "protocol.md").read_bytes() == protocol.read_bytes()
    original = result.read_bytes()
    with pytest.raises(FileExistsError):
        module.snapshot_baseline(cfg, destination, protocol)
    assert result.read_bytes() == original
    assert metrics_path.read_text() == '{"accuracy": 0.5}'
