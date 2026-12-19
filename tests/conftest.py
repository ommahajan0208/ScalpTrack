"""Shared pytest fixtures: configuration and tiny synthetic images (no dataset download needed)."""

import numpy as np
import pytest
from PIL import Image

from scalptrack import synthetic as syn
from scalptrack.config import load_config


def pytest_addoption(parser):
    parser.addoption('--run-model-integration', action='store_true', default=False,
                     help='Run local pretrained backbone and real-bundle integration checks')


def pytest_collection_modifyitems(config, items):
    if not config.getoption('--run-model-integration'):
        marker = pytest.mark.skip(reason='Enable with --run-model-integration after provisioning model assets')
        for item in items:
            if 'integration' in item.keywords:
                item.add_marker(marker)


@pytest.fixture(scope="session")
def cfg():
    return load_config()


@pytest.fixture
def hair_rgb():
    return syn.render_hair_image(syn.straight_shafts(4, 5.0, 90.0, size=128)["mask"], seed=1)


@pytest.fixture
def png_path(tmp_path, hair_rgb):
    p = tmp_path / "hair.png"
    Image.fromarray(hair_rgb).save(p)
    return p


@pytest.fixture
def synthetic_table(cfg):
    """Small model-free classification table shared by bundle regression tests."""
    from scalptrack import classification as clf
    from scalptrack.audit import grouped_stratified_split

    samples = syn.synthetic_classification_set(6, 2, seed=2, size=96)
    table = clf.feature_table_from_arrays(samples, cfg)
    table["split"] = grouped_stratified_split(
        table["duplicate_group_id"], table["canonical_label"], (0.6, 0.2, 0.2), 0
    ).values
    return table


@pytest.fixture
def class_folder_dataset(tmp_path):
    """Tiny <root>/<split>/<class>/ export with one exact duplicate across splits and one corrupt file."""
    root = tmp_path / "proj"
    base = root / "data" / "raw" / "toy"
    rng = np.random.default_rng(0)
    for si, split in enumerate(("train", "val", "test")):
        for ci, cls in enumerate(("Class A", "Class B")):
            d = base / "Wrapper" / split / cls
            d.mkdir(parents=True)
            for k in range(4):
                img = syn.synthetic_texture_sample(
                    "synthetic_sparse_strands" if cls == "Class A" else "synthetic_flaky_surface",
                    seed=100 * si + 10 * ci + k,
                    size=64,
                )
                Image.fromarray(img).save(d / f"{k}.png")
    # exact duplicate of a train image placed in test -> leakage that must be detected
    (base / "Wrapper" / "test" / "Class A" / "dup.png").write_bytes(
        (base / "Wrapper" / "train" / "Class A" / "0.png").read_bytes()
    )
    (base / "Wrapper" / "train" / "Class B" / "broken.jpg").write_bytes(b"not a jpeg at all")
    (base / "Wrapper" / "readme.txt").write_text("notes")
    return root, base, rng
