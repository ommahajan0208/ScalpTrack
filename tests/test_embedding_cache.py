import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd


def test_embedding_cache_reuses_content_and_invalidates_modified_image(tmp_path, monkeypatch):
    script = Path(__file__).resolve().parents[1] / "scripts/embed_dataset.py"
    spec = importlib.util.spec_from_file_location("embedding_script_fixture", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    image = tmp_path / "image.png"
    image.write_bytes(b"first content")
    manifest = pd.DataFrame([{"image_id": "same-path-id", "relative_path": image.name, "readable": True}])
    monkeypatch.setattr(module, "load_manifest", lambda _: manifest)
    calls = []

    class FakeBackbone:
        def __init__(self, *args):
            pass

        def embed_paths(self, paths, **kwargs):
            calls.extend(paths)
            return np.full((len(paths), 1280), len(calls), dtype=np.float32)

    monkeypatch.setattr(module, "Backbone", FakeBackbone)
    cfg = {
        "root": str(tmp_path),
        "paths": {"derived": "derived", "manifests": "manifests"},
        "datasets": {"sources": {"toy": {"dir": "."}}},
        "image": {},
        "deep": {"weights_path": "unused", "weights_sha256": "unused"},
    }
    module.load_or_compute(cfg, "toy")
    module.load_or_compute(cfg, "toy")
    assert len(calls) == 1
    image.write_bytes(b"changed content at the same path")
    _, embeddings = module.load_or_compute(cfg, "toy")
    assert len(calls) == 2
    assert np.all(embeddings == 2)
    cfg["deep"]["weights_sha256"] = "changed-backbone"
    module.load_or_compute(cfg, "toy")
    assert len(calls) == 3
