"""Pretrained-CNN embeddings (transfer learning) for condition classification and out-of-distribution checks.

A frozen ImageNet-pretrained MobileNetV2 (3.5M parameters, the model named in the project spec)
turns each image into a 1280-D, L2-normalised
embedding. A small linear head is trained on top (``scripts/train_deep.py``). Frozen features
are used deliberately: the dataset holds far fewer independent photos than images (heavy
augmentation), so fine-tuning millions of weights would mostly memorise those copies.

The same embeddings support:
* near-duplicate detection that survives rotation, colour jitter and cropping;
* out-of-distribution detection (cosine similarity to the nearest training image).
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

BACKBONE = "mobilenet_v2"
PREPROCESSING_VERSION = "mobilenet_v2_center_crop_v1"
LETTERBOX_VERSION = "mobilenet_v2_letterbox_224_v1"
PREPROCESSING_VERSIONS = (PREPROCESSING_VERSION, LETTERBOX_VERSION)
EMBED_DIM = 1280
INPUT_SIZE = 224
RESIZE_SIZE = 256
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class WeightAssetError(RuntimeError):
    """The offline pretrained backbone asset is unavailable or invalid."""


def preprocess_image(rgb: np.ndarray, version: str = PREPROCESSING_VERSION) -> np.ndarray:
    """Versioned geometry; letterbox preserves the full field with ImageNet-mean padding."""
    if version == PREPROCESSING_VERSION:
        return Backbone.preprocess(rgb)
    if version != LETTERBOX_VERSION:
        raise ValueError(f'Unsupported preprocessing: {version}')
    im = Image.fromarray(rgb)
    scale = INPUT_SIZE / max(im.size)
    size = tuple(max(1, round(side * scale)) for side in im.size)
    resized = np.asarray(im.resize(size, Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    arr = np.broadcast_to(_MEAN, (INPUT_SIZE, INPUT_SIZE, 3)).copy()
    left, top = (INPUT_SIZE - size[0]) // 2, (INPUT_SIZE - size[1]) // 2
    arr[top:top + size[1], left:left + size[0]] = resized
    return ((arr - _MEAN) / _STD).transpose(2, 0, 1)


class Backbone:
    """Frozen MobileNetV2 feature extractor (global-average-pooled, L2-normalised)."""

    def __init__(self, weights_path: str | Path, weights_sha256: str, threads: int | None = None,
                 preprocessing_version: str = PREPROCESSING_VERSION):
        if preprocessing_version not in PREPROCESSING_VERSIONS:
            raise ValueError(f'Unsupported preprocessing: {preprocessing_version}')
        self.preprocessing_version = preprocessing_version
        path = Path(weights_path)
        if len(weights_sha256) != 64 or any(c not in "0123456789abcdef" for c in weights_sha256.lower()):
            raise WeightAssetError("Configure the full 64-character SHA-256 for the offline weights")
        if not path.is_file():
            raise WeightAssetError(f"MobileNetV2 weight asset is missing: {path}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest.lower() != weights_sha256.lower():
            raise WeightAssetError(
                f"MobileNetV2 weight asset checksum mismatch for {path}; expected {weights_sha256}, got {digest}"
            )

        import torch
        try:
            import torchvision.models as models
        except Exception as exc:
            raise RuntimeError("Torchvision is not importable; install the supported torch/torchvision pair") from exc

        torch.set_num_threads(threads or min(os.cpu_count() or 4, 2))
        net = models.mobilenet_v2(weights=None)
        try:
            state = torch.load(path, map_location="cpu", weights_only=True)
        except TypeError:  # torch < 2.0 compatibility for old cached environments
            state = torch.load(path, map_location="cpu")
        net.load_state_dict(state.get("state_dict", state), strict=True)
        net.classifier = torch.nn.Identity()  # drop dropout + the 1000-class ImageNet head; keep pooled features
        self.net = net.eval()
        self.torch = torch


    @staticmethod
    def preprocess(rgb: np.ndarray) -> np.ndarray:
        """Resize the short side to 256, centre-crop 224, normalise with ImageNet statistics. Returns CHW float32."""
        im = Image.fromarray(rgb)
        w, h = im.size
        scale = RESIZE_SIZE / min(w, h)
        im = im.resize((max(INPUT_SIZE, round(w * scale)), max(INPUT_SIZE, round(h * scale))), Image.Resampling.BILINEAR)
        w, h = im.size
        left, top = (w - INPUT_SIZE) // 2, (h - INPUT_SIZE) // 2
        arr = np.asarray(im.crop((left, top, left + INPUT_SIZE, top + INPUT_SIZE)), dtype=np.float32) / 255.0
        return ((arr - _MEAN) / _STD).transpose(2, 0, 1)

    def embed(self, images: list[np.ndarray], batch_size: int = 32) -> np.ndarray:
        """Embeddings for a list of RGB uint8 arrays, shape (n, 1280), unit length."""
        out = []
        with self.torch.inference_mode():
            for s in range(0, len(images), batch_size):
                batch = np.stack([preprocess_image(im, getattr(self, 'preprocessing_version', PREPROCESSING_VERSION))
                                  for im in images[s : s + batch_size]])
                feats = self.net(self.torch.from_numpy(batch)).numpy()
                out.append(feats)
        emb = np.concatenate(out) if out else np.zeros((0, EMBED_DIM), np.float32)
        return normalise(emb)

    def embed_paths(self, paths: list[Path], batch_size: int = 32, progress: bool = True) -> np.ndarray:
        """Embeddings for image files (EXIF-corrected RGB), streamed in batches."""
        chunks = []
        for s in range(0, len(paths), batch_size):
            chunks.append(self.embed([load_rgb(p) for p in paths[s : s + batch_size]], batch_size))
            if progress and (s // batch_size) % 25 == 0:
                print(f"[embed] {min(s + batch_size, len(paths))}/{len(paths)}", flush=True)
        return np.concatenate(chunks) if chunks else np.zeros((0, EMBED_DIM), np.float32)


def runtime_compatibility() -> dict[str, str]:
    """Return versions used in the deep runtime without loading weights."""
    import torch
    import torchvision

    return {"torch": torch.__version__, "torchvision": torchvision.__version__, "backbone": BACKBONE}


def validate_bundle(bundle: dict, config: dict | None = None) -> None:
    """Fail closed for bundles that cannot be interpreted by this runtime."""
    if bundle.get('bundle_version') == '4.0':
        from scalptrack.model_release import validate_v4
        validate_v4(bundle, config)
        return
    required = ("bundle_version", "model_id", "backbone", "classes", "match_scorer", "model", "deep_runtime",
                "config_hash", "dataset", "split_hash", "preprocessing_version", "threshold_calibration",
                "training_timestamp", "expected_input_format")
    missing = [key for key in required if key not in bundle]
    if missing:
        raise ValueError(f"Incompatible deep model bundle; missing: {', '.join(missing)}")
    if bundle['bundle_version'] != '3.0':
        raise ValueError(f"Unsupported deep bundle version {bundle['bundle_version']!r}; retrain with scripts/train_deep.py")
    if bundle.get('model_type') != 'frozen_mobilenetv2_linear_head':
        raise ValueError('Unsupported deep model family')
    if config is not None and bundle['config_hash'] != config_hash(config):
        raise ValueError('Deep bundle configuration hash does not match the current configuration; retrain the model')
    classes = bundle['classes']
    scorer = bundle['match_scorer']
    if not classes or list(bundle['model'].classes_) != list(classes) or list(scorer.classes) != list(classes):
        raise ValueError('Deep bundle class order does not match its model and scorer')
    thresholds = bundle.get('condition_thresholds', {})
    if set(thresholds) != set(scorer.match_classes) or not thresholds:
        raise ValueError('Deep bundle must have a threshold for every calibrated condition')
    if any(not np.isfinite(v) or not 0 <= v <= 1 for v in thresholds.values()):
        raise ValueError('Deep bundle condition thresholds must be finite scores in [0, 1]')
    for key in ('match_level', 'ood_similarity_threshold', 'healthy_threshold'):
        if key not in bundle or not np.isfinite(bundle[key]):
            raise ValueError(f'Deep bundle is missing a finite {key}')
    if bundle["backbone"] != BACKBONE:
        raise ValueError(f"Incompatible deep model backbone '{bundle['backbone']}', expected '{BACKBONE}'")
    runtime = runtime_compatibility()
    saved = bundle["deep_runtime"]
    for key in ("torch", "torchvision", "backbone"):
        if saved.get(key) != runtime[key]:
            raise ValueError(f"Incompatible deep runtime {key}: bundle has {saved.get(key)!r}, runtime has {runtime[key]!r}")
    if bundle["preprocessing_version"] != PREPROCESSING_VERSION:
        raise ValueError(f"Unsupported preprocessing version {bundle['preprocessing_version']!r}")
    expected = {"color_order": "RGB", "dtype": "uint8", "shape": ["H", "W", 3]}
    if bundle["expected_input_format"] != expected:
        raise ValueError("Deep bundle input format does not match the runtime contract")


def config_hash(config: dict) -> str:
    """Stable hash for the inference-affecting configuration."""
    portable = {k: v for k, v in config.items() if k not in ('root', 'config_path')}
    payload = json.dumps(portable, sort_keys=True, separators=(",", ":"), default=str).encode()
    return hashlib.sha256(payload).hexdigest()


def make_bundle_metadata(config: dict, dataset_source: str, dataset_version: str | None,
                         split_hash: str, thresholds: dict) -> dict:
    """Create auditable metadata shared by training and inference bundles."""
    import torch
    import torchvision
    return {
        "bundle_version": "3.0",
        "backbone": BACKBONE,
        "config_hash": config_hash(config),
        "dataset": {"source": dataset_source, "version": dataset_version},
        "split_hash": split_hash,
        "preprocessing_version": PREPROCESSING_VERSION,
        "threshold_calibration": thresholds,
        "training_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "expected_input_format": {"color_order": "RGB", "dtype": "uint8", "shape": ["H", "W", 3]},
        "deep_runtime": {"torch": torch.__version__, "torchvision": torchvision.__version__, "backbone": BACKBONE},
        "platform": {"python": platform.python_version()},
    }


def calibrate_condition_thresholds(match_scores: np.ndarray, labels: np.ndarray, classes: list[str],
                                   target_recall: float = 0.90) -> tuple[dict[str, float], dict]:
    """Calibrate independent lower score thresholds using validation data only."""
    if not 0 < target_recall <= 1:
        raise ValueError("target_recall must be in (0, 1]")
    labels = np.asarray(labels)
    thresholds, report = {}, {}
    for j, cls in enumerate(classes):
        values = np.asarray(match_scores)[labels == cls, j]
        if len(values) == 0:
            raise ValueError(f"Cannot calibrate {cls!r}: validation has no samples")
        threshold = float(np.quantile(values, 1.0 - target_recall, method="lower"))
        thresholds[cls] = threshold
        positive = labels == cls
        predicted = np.asarray(match_scores)[:, j] >= threshold
        tp = int((predicted & positive).sum())
        fp = int((predicted & ~positive).sum())
        report[cls] = {"threshold": threshold, "n_validation": int(len(values)),
                       "precision": tp / max(tp + fp, 1),
                       "false_positive_rate": fp / max(int((~positive).sum()), 1),
                       "recall": float((values >= threshold).mean()), "target_recall": target_recall}
    return thresholds, report


def load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.uint8)


def normalise(x: np.ndarray) -> np.ndarray:
    """Scale each row to unit L2 norm (cosine similarity becomes a dot product)."""
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def max_similarity(query: np.ndarray, reference: np.ndarray, chunk: int = 2048, exclude_self: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """For each query row: the highest cosine similarity to any reference row, and that row's index."""
    best = np.full(len(query), -1.0, dtype=np.float32)
    arg = np.zeros(len(query), dtype=np.int64)
    for s in range(0, len(query), chunk):
        sim = query[s : s + chunk] @ reference.T
        if exclude_self:
            rows = np.arange(s, min(s + chunk, len(query)))
            sim[rows - s, rows] = -1.0
        arg[s : s + chunk] = sim.argmax(axis=1)
        best[s : s + chunk] = sim.max(axis=1)
    return best, arg


def similar_pairs(emb: np.ndarray, threshold: float, chunk: int = 1024) -> np.ndarray:
    """All index pairs (i < j) whose embedding cosine similarity is at least ``threshold``."""
    pairs = []
    for s in range(0, len(emb), chunk):
        sim = emb[s : s + chunk] @ emb.T
        ii, jj = np.nonzero(sim >= threshold)
        ii = ii + s
        keep = jj > ii
        if keep.any():
            pairs.append(np.stack([ii[keep], jj[keep]], axis=1))
    return np.concatenate(pairs) if pairs else np.zeros((0, 2), dtype=np.int64)


class MatchScorer:
    """Per-condition match scores that do NOT have to add up to 100%.

    Softmax scores always sum to 1, so a photo unlike every condition still puts most of its score
    on one class. Here each condition is scored on its own:

    raw_c   = log p_head(c) + weight * mean cosine of the k most similar TRAIN photos of class c
    match_c = share of reference photos of class c whose raw_c is at most this photo's raw_c,
              times (1 - p_head(healthy)) when the head has a healthy class.
              This empirical percentile has no certified conformal or disease-probability interpretation.

    A typical photo of condition c gets a match around 50% for c. A photo that is atypical for every
    condition, or that the head considers healthy, gets a low match for all of them. Only classes
    represented in the supplied reference photos get a match score (``match_classes``).
    Historical bundles use validation references; Phase 5 uses TRAIN-only groups
    disjoint from head fitting and policy development.
    """

    def __init__(self, head, train_emb: np.ndarray, train_y: np.ndarray, k: int = 5, weight: float = 20.0,
                 healthy_label: str | None = None):
        self.head, self.k, self.weight = head, k, weight
        self.classes = list(head.classes_)
        self.healthy_label = healthy_label if healthy_label in self.classes else None
        emb = normalise(train_emb).astype(np.float16)
        self.train_emb = {c: emb[np.asarray(train_y) == c] for c in self.classes}
        self.reference: dict[str, np.ndarray] = {}

    @property
    def match_classes(self) -> list[str]:
        return list(self.reference)

    def nearest_similarity(self, x: np.ndarray) -> np.ndarray:
        """Cosine similarity of each row to its nearest training photo (any class)."""
        x = normalise(x)
        return np.max([(x @ e.astype(np.float32).T).max(1) for e in self.train_emb.values()], axis=0)

    def healthy_probability(self, x: np.ndarray) -> np.ndarray:
        if self.healthy_label is None:
            return np.zeros(len(x))
        return self.head.predict_proba(normalise(x))[:, self.classes.index(self.healthy_label)]

    def raw(self, x: np.ndarray) -> np.ndarray:
        x = normalise(x)
        sim = np.stack([np.sort(x @ self.train_emb[c].astype(np.float32).T, 1)[:, -self.k:].mean(1) for c in self.classes], 1)
        return np.log(self.head.predict_proba(x) + 1e-9) + self.weight * sim

    def calibrate(self, x_val: np.ndarray, y_val: np.ndarray) -> MatchScorer:
        raw, y_val = self.raw(x_val), np.asarray(y_val)
        self.reference = {c: np.sort(raw[y_val == c, j]) for j, c in enumerate(self.classes) if (y_val == c).any()}
        return self

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """Match scores, one column per ``match_classes`` entry."""
        raw = self.raw(x)
        out = np.zeros((len(x), len(self.reference)))
        for j, (c, ref) in enumerate(self.reference.items()):
            out[:, j] = np.searchsorted(ref, raw[:, self.classes.index(c)], side="right") / (len(ref) + 1)
        return out * (1.0 - self.healthy_probability(x))[:, None]


def occlude(rgb: np.ndarray, keep: str, fraction: float = 0.6) -> np.ndarray:
    """Grey out the centre (``keep='border'``) or the border (``keep='centre'``) - a shortcut-learning probe."""
    h, w = rgb.shape[:2]
    y0, y1 = int(h * (1 - fraction) / 2), int(h * (1 + fraction) / 2)
    x0, x1 = int(w * (1 - fraction) / 2), int(w * (1 + fraction) / 2)
    out = rgb.copy()
    if keep == "border":
        out[y0:y1, x0:x1] = 128
    elif keep == "centre":
        centre = out[y0:y1, x0:x1].copy()
        out[:] = 128
        out[y0:y1, x0:x1] = centre
    else:
        raise ValueError("keep must be 'border' or 'centre'")
    return out
