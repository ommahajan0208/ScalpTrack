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
