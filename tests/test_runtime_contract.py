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
    from scalptrack.io_utils import file_sha256
    from scalptrack.model_release import resolve_active
    model = resolve_active(cfg)
    assert resources.model_artifact_sha256 == file_sha256(model)
    image = next(iter(engine.sample_images(resources).values()))
    rgb = engine.decode_upload(image.read_bytes())
    result = engine.analyze(rgb, resources)
    assert result["result"]["classification"]["model_id"] == resources.bundle["model_id"]
    assert len(result["result"]["classification"]["class_scores"]) == len(resources.bundle['classes'])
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


@pytest.mark.parametrize('orientation,size,roi', [
    (1, (1601, 1001), (1, 1, 1601, 1001)),
    (6, (1601, 1001), (0, 1, 1001, 1601)),
    (1, (1001, 1601), (999, 1599, 1001, 1601)),
    (1, (320, 240), (0, 0, 320, 240)),
])
def test_cli_app_roi_and_export_agreement(cfg, monkeypatch, tmp_path, orientation, size, roi):
    import csv
    import json

    import matplotlib.pyplot as plt
    from PIL import Image

    from app import engine
    from scalptrack.io_utils import load_image, map_roi
    from scripts import run_pipeline

    image = tmp_path / 'input.jpg'
    rgb = np.random.default_rng(17).integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)
    exif = Image.Exif()
    exif[274] = orientation
    Image.fromarray(rgb).save(image, exif=exif)
    res = engine.Resources(cfg, {'model_id': 'fixture'}, 0.1, 0.2, None,
                           model_artifact_sha256='a' * 64, policy_id='fixture-policy')
    monkeypatch.setattr(engine, 'load_resources', lambda _: res)
    calls = []

    def classify(pixels, resources, *, domain='full_image'):
        calls.append(pixels.copy())
        return {'status': 'ok', 'predicted_label': 'fixture', 'class_scores': {'fixture': 0.8},
                'top_score': 0.8, 'p_healthy': 0.0, 'similarity': 0.9, 'verdict': 'match', 'model_id': 'fixture'}

    monkeypatch.setattr(engine, 'classify', classify)
    normalized = engine.decode_upload(image.read_bytes())
    native = load_image(image)
    if orientation == 6:
        assert native.shape[:2] == (size[0], size[1])
    transform = map_roi(native.shape, normalized.shape, roi)
    x0, y0, x1, y1 = transform['normalized_roi_xyxy']
    app = engine.analyze(normalized, res, roi=(x0, y0, x1, y1), coordinate_transform=transform)['result']
    out = tmp_path / 'export'
    try:
        assert run_pipeline.main(['--image', str(image), '--roi', *map(str, roi), '--out', str(out)]) == 0
    finally:
        plt.close('all')
    exported = json.loads(next(out.glob('*.json')).read_text())
    assert exported['classification'] == app['classification']
    assert exported['roi_xyxy'] == [x0, y0, x1, y1]
    if min(x1 - x0, y1 - y0) >= 128:
        assert len(calls) == 2
        assert np.array_equal(calls[-1], normalized[y0:y1, x0:x1])
    else:
        assert not calls
        assert exported['classification']['verdict'] == 'unavailable'
    with next(out.glob('*.csv')).open(newline='') as fh:
        row = next(csv.DictReader(fh))
    assert json.loads(row['classification.input.effective_roi_xyxy']) == [x0, y0, x1, y1]
    assert row['classification.input.roi_sha256'] == app['classification']['input']['roi_sha256']
    with Image.open(next(out.glob('*.png'))) as panel:
        assert json.loads(panel.info['Description'])['classification'] == app['classification']


@pytest.mark.parametrize('roi', [(-1, 0, 1601, 1001), (0, 0, 1602, 1001), (1, 0, 1, 10), (9, 9, 8, 8)])
def test_mapping_rejects_invalid_original_roi_before_rounding(roi):
    from scalptrack.io_utils import ROIError, map_roi

    with pytest.raises(ROIError):
        map_roi((1001, 1601, 3), (640, 1024, 3), roi)


def test_roi_mapping_encloses_fractional_boundaries():
    from scalptrack.io_utils import map_roi

    result = map_roi((1001, 1601, 3), (640, 1024, 3), (1, 1, 1600, 1000))
    assert result['normalized_roi_xyxy'] == [0, 0, 1024, 640]
    assert result['original_roi_xyxy'] == [1, 1, 1600, 1000]
    assert result['scale_x'] == 1024 / 1601


def test_cli_synthetic_roi_and_scale_do_not_load_a_path(cfg, monkeypatch, tmp_path):
    import matplotlib.pyplot as plt

    from app import engine
    from scripts import run_pipeline

    res = engine.Resources(cfg, {'model_id': 'fixture'}, 0.1, 0.2, None)
    monkeypatch.setattr(engine, 'load_resources', lambda _: res)

    def no_file(*args):
        raise AssertionError('Array input must derive dimensions from the array')

    monkeypatch.setattr(run_pipeline, 'load_image', no_file)
    try:
        assert run_pipeline.main(['--synthetic-demo', '--roi', '1', '1', '50', '50',
                                  '--pixel-scale-um', '2', '--scale-source', 'fixture',
                                  '--out', str(tmp_path)]) == 0
    finally:
        plt.close('all')


@pytest.mark.parametrize('verdict', ['match', 'ambiguous', 'no_match', 'ood', 'unavailable'])
def test_all_policy_verdicts_agree_across_cli_json_csv_png(cfg, monkeypatch, tmp_path, verdict):
    import csv
    import json

    import matplotlib.pyplot as plt
    from PIL import Image

    from app import engine
    from scripts import run_pipeline

    values = [.9, .1] if verdict != 'ambiguous' else [.9, .9]
    if verdict == 'no_match':
        values = [.1, .1]

    class Scorer:
        match_classes = ['psoriasis', 'contact_dermatitis']

        def __call__(self, _):
            return np.array([values])

        def nearest_similarity(self, _):
            return np.array([.1 if verdict == 'ood' else .9])

        def healthy_probability(self, _):
            return np.array([1.])  # Healthy reporting must remain disabled.

    res = engine.Resources(cfg, {'model_id': 'fixture', 'match_scorer': Scorer()}, .5, .5, None,
                           backbone=SimpleNamespace(embed=lambda _: np.ones((1, 4))),
                           healthy_threshold=.5, condition_thresholds=dict.fromkeys(Scorer.match_classes, .5),
                           model_artifact_sha256='f' * 64)
    monkeypatch.setattr(engine, 'load_resources', lambda _: res)
    rgb = np.random.default_rng(17).integers(0, 255, (160, 320, 3), dtype=np.uint8)
    image = tmp_path / 'source.png'
    Image.fromarray(rgb).save(image)
    roi = (0, 0, 160, 160) if verdict == 'unavailable' else (0, 0, 320, 160)
    app = engine.analyze(rgb, res, roi=roi)['result']['classification']
    assert app['verdict'] == verdict
    assert (app['predicted_label'] is not None) == (verdict == 'match')
    try:
        assert run_pipeline.main(['--image', str(image), '--roi', *map(str, roi), '--out', str(tmp_path / 'export')]) == 0
    finally:
        plt.close('all')
    out = tmp_path / 'export'
    assert json.loads(next(out.glob('*.json')).read_text())['classification'] == app
    with next(out.glob('*.csv')).open(newline='') as fh:
        row = next(csv.DictReader(fh))
    assert row['classification.verdict'] == verdict
    assert row['classification.predicted_label'] == (app['predicted_label'] or '')
    with Image.open(next(out.glob('*.png'))) as image:
        assert json.loads(image.info['Description'])['classification'] == app
