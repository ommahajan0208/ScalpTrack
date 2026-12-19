import numpy as np
import pytest

from scalptrack import deep
from scalptrack import classification as clf


def test_condition_thresholds_are_independent_and_validation_only():
    scores = np.array([[0.90, 0.10], [0.70, 0.20], [0.10, 0.95], [0.20, 0.80]])
    thresholds, report = deep.calibrate_condition_thresholds(
        scores, np.array(["a", "a", "b", "b"]), ["a", "b"], target_recall=0.9
    )
    assert thresholds["a"] != thresholds["b"]
    assert set(report) == {"a", "b"}
    assert all(row["recall"] >= row["target_recall"] for row in report.values())


def test_classical_bundle_rejects_tampered_config(cfg, synthetic_table, tmp_path):
    selection = clf.select_on_validation(synthetic_table, cfg)
    path = clf.save_bundle(clf.make_bundle(selection, cfg, "image_classification", "synthetic", "fixture"),
                           tmp_path / "bundle.joblib")
    bundle = clf.load_bundle(path)
    bundle["config_snapshot"]["texture"]["feature_size"] += 1
    bundle["config_hash"] = "tampered"
    import joblib
    joblib.dump(bundle, path)
    with pytest.raises(ValueError, match="configuration hash"):
        clf.load_bundle(path)
