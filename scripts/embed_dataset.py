"""Compute (or reuse) frozen MobileNetV2 embeddings for every image in the audited manifest.

Usage (from the project root):  python scripts/embed_dataset.py
Writes data/derived/<source>_mobilenet_v2.npz with arrays ``image_id`` and ``emb`` (float16).
"""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

import numpy as np

from scalptrack.audit import load_manifest
from scalptrack.cache_utils import cache_metadata, is_compatible, write_metadata
from scalptrack.config import load_config, project_path
from scalptrack.deep import BACKBONE, PREPROCESSING_VERSION, PREPROCESSING_VERSIONS, Backbone, config_hash
from scalptrack.io_utils import file_sha256


def embeddings_path(cfg: dict, source: str, preprocessing_version=PREPROCESSING_VERSION) -> Path:
    if preprocessing_version not in PREPROCESSING_VERSIONS:
        raise ValueError('Unsupported embedding geometry')
    suffix = '' if preprocessing_version == PREPROCESSING_VERSION else f'_{preprocessing_version}'
    return project_path(cfg, "derived", f"{source}_{BACKBONE}{suffix}.npz")


def load_or_compute(cfg: dict, source: str, *, preprocessing_version=PREPROCESSING_VERSION,
                    image_ids=None) -> tuple[np.ndarray, np.ndarray]:
    """Return (image_ids, embeddings) for all manifest images, computing only missing ones."""
    manifest = load_manifest(project_path(cfg, "manifests", f"{source}_manifest.csv"))
    manifest = manifest[manifest["readable"].fillna(False).astype(bool)]
    if image_ids is not None:
        manifest = manifest[manifest.image_id.isin(image_ids)]
        if set(manifest.image_id) != set(image_ids):
            raise ValueError('Requested training images are missing or unreadable')
    path = embeddings_path(cfg, source, preprocessing_version)
    if image_ids is not None:
        scope = hashlib.sha256('\n'.join(sorted(image_ids)).encode()).hexdigest()[:16]
        path = path.with_name(f'{path.stem}_scope_{scope}{path.suffix}')
    expected_meta = cache_metadata(
        preprocessing_version=preprocessing_version, backbone=BACKBONE,
        config_hash=config_hash({"deep": cfg["deep"], "image": cfg["image"]}),
    )
    cache: dict[str, np.ndarray] = {}
    base = Path(cfg['root']) / cfg['datasets']['sources'][source]['dir']
    current_hashes = {row.image_id: file_sha256(base / row.relative_path) for row in manifest.itertuples()}
    if is_compatible(path, expected_meta):
        with np.load(path, allow_pickle=False) as data:
            if 'file_hash' in data:
                cache = {i: e for i, e, h in zip(data['image_id'].tolist(), data['emb'], data['file_hash'].tolist())
                         if current_hashes.get(i) == h}
    todo = manifest[~manifest["image_id"].isin(cache)]
    if len(todo):
        base = Path(cfg["root"]) / cfg["datasets"]["sources"][source]["dir"]
        t0 = time.perf_counter()
        weights = Path(cfg["root"]) / cfg["deep"]["weights_path"]
        backbone = Backbone(weights, cfg['deep']['weights_sha256'], cfg['deep'].get('torch_threads'))
        backbone.preprocessing_version = preprocessing_version
        for start in range(0, len(todo), 256):
            batch = todo.iloc[start:start + 256]
            emb = backbone.embed_paths([base / p for p in batch.relative_path], progress=False)
            cache.update(zip(batch.image_id.tolist(), emb.astype(np.float16)))
            ids = np.array(sorted(cache))
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix('.pending')
            with temporary.open('wb') as output:
                np.savez_compressed(output, image_id=ids,
                                    file_hash=np.array([current_hashes[i] for i in ids]),
                                    emb=np.stack([cache[i] for i in ids]).astype(np.float16))
            temporary.replace(path)
            write_metadata(path, expected_meta)
            print(f'[embed] {min(start + len(batch), len(todo))}/{len(todo)} new images; checkpoint saved ({time.perf_counter() - t0:.0f}s)', flush=True)
    ids = manifest["image_id"].to_numpy()
    return ids, (np.stack([cache[i] for i in ids]).astype(np.float32) if len(ids)
                 else np.zeros((0, 1280), dtype=np.float32))


if __name__ == "__main__":
    cfg = load_config()
    ids, emb = load_or_compute(cfg, cfg["datasets"]["primary"])
    print(f"[embed] {len(ids)} embeddings of dim {emb.shape[1]} -> {embeddings_path(cfg, cfg['datasets']['primary'])}")
