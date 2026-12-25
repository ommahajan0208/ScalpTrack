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


def test_training_geometry_caches_are_isolated_and_exclude_heldouts(tmp_path, monkeypatch):
    script = Path(__file__).resolve().parents[1] / 'scripts/embed_dataset.py'
    spec = importlib.util.spec_from_file_location('training_embedding_fixture', script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    from scalptrack.deep import LETTERBOX_VERSION, PREPROCESSING_VERSION
    (tmp_path / 'train.png').write_bytes(b'train')
    # The heldout image deliberately does not exist: even hashing it is forbidden.
    manifest = pd.DataFrame([{'image_id': i, 'relative_path': i + '.png', 'readable': True}
                             for i in ['train', 'heldout']])
    monkeypatch.setattr(module, 'load_manifest', lambda _: manifest)
    calls = []

    class FakeBackbone:
        def __init__(self, *args):
            pass

        def embed_paths(self, paths, **kwargs):
            calls.append((self.preprocessing_version, paths))
            return np.ones((len(paths), 1280), dtype=np.float32)

    monkeypatch.setattr(module, 'Backbone', FakeBackbone)
    cfg = {'root': str(tmp_path), 'paths': {'derived': 'derived', 'manifests': 'manifests'},
           'datasets': {'sources': {'toy': {'dir': '.'}}}, 'image': {},
           'deep': {'weights_path': 'unused', 'weights_sha256': 'unused'}}
    for geometry in [PREPROCESSING_VERSION, LETTERBOX_VERSION, PREPROCESSING_VERSION, LETTERBOX_VERSION]:
        ids, _ = module.load_or_compute(cfg, 'toy', image_ids=['train'], preprocessing_version=geometry)
        assert list(ids) == ['train']
    assert [g for g, _ in calls] == [PREPROCESSING_VERSION, LETTERBOX_VERSION]
    assert len(list((tmp_path / 'derived').glob('*.npz'))) == 2
    assert not module.embeddings_path(cfg, 'toy').exists()
