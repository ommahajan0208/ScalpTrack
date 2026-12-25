import importlib.util
import io
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from scalptrack import io_utils


@pytest.fixture
def engine():
    spec = importlib.util.spec_from_file_location(
        "app_engine_fixture", Path(__file__).resolve().parents[1] / "app/engine.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_app_uses_canonical_upload_decoder(engine, hair_rgb):
    data = io.BytesIO()
    Image.fromarray(hair_rgb).save(data, format="PNG")
    assert np.array_equal(engine.decode_upload(data.getvalue()), io_utils.decode_upload(data.getvalue()))
    with pytest.raises(engine.UploadError):
        engine.decode_upload(b"not an image")


def test_lower_scoring_condition_can_pass_its_own_threshold(engine):
    scorer = SimpleNamespace(
        match_classes=["a", "b"],
        nearest_similarity=lambda _: np.array([0.9]),
        healthy_probability=lambda _: np.array([0.0]),
    )

    class Scores:
        match_classes = scorer.match_classes
        nearest_similarity = staticmethod(scorer.nearest_similarity)
        healthy_probability = staticmethod(scorer.healthy_probability)

        def __call__(self, _):
            return np.array([[0.6, 0.5]])

    resources = engine.Resources(
        {},
        {"match_scorer": Scores(), "model_id": "fixture"},
        0.1,
        0.2,
        None,
        backbone=SimpleNamespace(embed=lambda _: np.zeros((1, 1280))),
        condition_thresholds={"a": 0.8, "b": 0.4},
    )
    result = engine.classify(np.zeros((128, 128, 3), np.uint8), resources)
    assert result["verdict"] == "match"
    assert result["predicted_label"] == "b"
    assert result["condition_threshold"] == 0.4


def test_resource_identity_tracks_bytes_and_config(engine, cfg, tmp_path, monkeypatch):
    import copy

    config = copy.deepcopy(cfg)
    config["root"] = str(tmp_path)
    source = config["datasets"]["primary"]
    model = tmp_path / config["paths"]["models"] / source / "deep_bundle.joblib"
    weights = tmp_path / config["deep"]["weights_path"]
    model.parent.mkdir(parents=True)
    weights.parent.mkdir(parents=True)
    model.write_bytes(b"model A")
    weights.write_bytes(b"weights A")
    monkeypatch.setattr(engine, "load_config", lambda _: config)
    initial = engine.resource_identity()
    assert initial == engine.resource_identity()
    model.write_bytes(b"model B")  # same path and byte length
    replaced = engine.resource_identity()
    assert initial[1] != replaced[1]
    assert initial[0] == replaced[0]
    weights.write_bytes(b"weights B")
    assert engine.resource_identity()[2] != initial[2]
    config["quality"]["blur_laplacian_var_min"] += 1
    assert engine.resource_identity()[0] != initial[0]
    model.unlink()
    assert engine.resource_identity()[1] is None


def test_embedding_receives_only_exact_roi_pixels(engine, cfg):
    recorded = []

    class RecordingBackbone:
        def embed(self, images):
            recorded.extend(im.copy() for im in images)
            return np.array([[images[0].mean() / 255]])

    class Scorer:
        match_classes = ['fixture']

        def nearest_similarity(self, emb):
            return np.ones(len(emb))

        def healthy_probability(self, emb):
            return np.zeros(len(emb))

        def __call__(self, emb):
            return emb

    res = engine.Resources(cfg, {'model_id': 'fixture', 'match_scorer': Scorer()}, 0.1, 0.2, None,
                           backbone=RecordingBackbone(), condition_thresholds={'fixture': 0.1})
    rgb = np.random.default_rng(17).integers(0, 255, (160, 320, 3), dtype=np.uint8)
    rgb[:, 160:] //= 3
    roi = (160, 0, 320, 160)
    cropped = engine.analyze(rgb, res, roi=roi)['result']
    assert np.array_equal(recorded[-1], rgb[:, 160:])
    assert cropped['_arrays']['roi_rgb'].shape == recorded[-1].shape
    assert cropped['classification']['input']['roi_sha256'] == io_utils.array_sha256(recorded[-1])
    assert cropped['classification']['input']['scope'] == 'roi'
    assert cropped['classification']['research_mode'] is True
    changed = rgb.copy()
    changed[:, :160] = 255 - changed[:, :160]
    assert engine.analyze(changed, res, roi=roi)['result']['classification'] == cropped['classification']
    full = engine.analyze(rgb, res)['result']['classification']
    assert np.array_equal(recorded[-1], rgb)
    assert full == engine.analyze(rgb, res, roi=(0, 0, 320, 160))['result']['classification']
    before = len(recorded)
    small = engine.analyze(rgb, res, roi=(0, 0, 127, 160))['result']
    assert len(recorded) == before
    assert small['classification']['status'] == 'unavailable'
    assert small['classification']['predicted_label'] is None
    assert small['hair_count']['status'] == 'exploratory'
    with pytest.raises(engine.UploadError):
        engine.analyze(rgb, res, roi=(0, 0, 321, 160))
    assert len(recorded) == before
