"""Inference layer for the web app: a thin wrapper around the existing ScalpTrack pipeline.

Nothing here invents results. The condition prediction comes from the saved v2 model
(frozen MobileNetV2 embeddings + linear head, ``scripts/train_deep.py``); hair
measurements come from ``scalptrack.pipeline.analyze_image``.

Every photo goes through these checks, in order:
1. Out-of-distribution: the photo must resemble the training images (cosine similarity of its
   embedding to the nearest training image, threshold calibrated on validation).
2. Healthy: if the model's probability for the "healthy" class reaches ``healthy_threshold``, the
   scalp is reported as healthy-looking.
3. Match level: each condition gets its own match score (``deep.MatchScorer``; scores do not add up
   to 100%). A condition is reported if its match reaches the match level, chosen on validation
   to keep recall high (the true condition is reported for >= 95% of validation photos).
"""

from __future__ import annotations

import json
import logging
import sys
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from scalptrack import deep  # noqa: E402
from scalptrack.config import load_config, project_path  # noqa: E402
from scalptrack.io_utils import ImageLoadError  # noqa: E402
from scalptrack.io_utils import decode_upload as _decode_upload  # noqa: E402
from scalptrack.logging_utils import configure_logging  # noqa: E402
from scalptrack.pipeline import analyze_image  # noqa: E402
from scalptrack.segmentation import overlay_mask  # noqa: E402

MAX_SIDE_PX = 1024  # uploads are downscaled to roughly the training resolution (720 x 472)
MIN_SIDE_PX = 128
MAX_DECODED_PIXELS = 20_000_000
LOGGER = logging.getLogger("scalptrack.app")
configure_logging()


class UploadError(ValueError):
    """The uploaded file is not a usable image."""


@dataclass
class Resources:
    cfg: dict
    bundle: dict | None
    threshold: float | None  # match level: minimum per-condition match score to report a condition
    ood_threshold: float | None  # nearest-train cosine similarity threshold (validation-calibrated)
    test_metrics: dict | None
    report: dict = field(default_factory=dict)
    model_error: str | None = None
    backbone: deep.Backbone | None = None
    healthy_threshold: float | None = None  # None when the model was trained without a healthy class
    condition_thresholds: dict[str, float] = field(default_factory=dict)


def load_resources(config_path: str | Path | None = None) -> Resources:
    """Load the configuration, the v2 model bundle, its thresholds and the frozen backbone."""
    cfg = load_config(config_path)
    source = cfg["datasets"]["primary"]
    path = project_path(cfg, "models", source, "deep_bundle.joblib")
    if not path.is_file():
        return Resources(cfg, None, None, None, None, model_error=(
            f"No trained model at {path}. Run: python scripts/embed_dataset.py, then python scripts/train_deep.py"))
    try:
        bundle = joblib.load(path)
        deep.validate_bundle(bundle, cfg)
    except Exception as exc:
        return Resources(cfg, None, None, None, None, model_error=f"The deep model bundle is incompatible: {exc}")
    if "match_scorer" not in bundle:
        return Resources(cfg, None, None, None, None, model_error=(
            f"The model at {path} is outdated (no per-condition match scores). Re-run: python scripts/train_deep.py"))
    report_path = project_path(cfg, "results", "model_v2", "metrics.json")
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else {}
    try:
        weights = Path(cfg["root"]) / cfg["deep"]["weights_path"]
        backbone = deep.Backbone(weights, cfg["deep"]["weights_sha256"], cfg["deep"].get("torch_threads"))
    except Exception as exc:
        return Resources(cfg, None, None, None, None, model_error=f"Deep runtime is unavailable: {exc}")
    return Resources(
        cfg=cfg,
        bundle=bundle,
        threshold=float(bundle["match_level"]),
        healthy_threshold=float(bundle["healthy_threshold"]) if bundle.get("healthy_label") else None,
        ood_threshold=float(bundle["ood_similarity_threshold"]),
        test_metrics=report.get("after_embedding_head_v2_split"),
        report=report,
        backbone=backbone,
        condition_thresholds={k: float(v) for k, v in bundle.get("condition_thresholds", {}).items()},
    )


def sample_images(res: Resources) -> dict[str, Path]:
    """One image per condition from the v2 TEST split (never used for training or model selection)."""
    cfg = res.cfg
    source = cfg["datasets"]["primary"]
    splits = project_path(cfg, "manifests", f"{source}_splits_v2.csv")
    base = Path(cfg["root"]) / cfg["datasets"]["sources"][source]["dir"]
    if not splits.is_file():
        return {}
    m = pd.read_csv(splits)
    m = m[m["split_v2"] == "test"].sort_values("relative_path").groupby("canonical_label").head(1)
    labels = {r.canonical_label: r.relative_path for r in m.itertuples()}
    return {k.replace("_", " ").title(): base / v for k, v in sorted(labels.items()) if (base / v).is_file()}


def decode_upload(data: bytes) -> np.ndarray:
    """Decode an uploaded file to an EXIF-corrected RGB array, downscaled to ``MAX_SIDE_PX``."""
    try:
        arr = _decode_upload(data, min_side_px=MIN_SIDE_PX, max_side_px=MAX_SIDE_PX,
                             max_decoded_pixels=MAX_DECODED_PIXELS)
    except ImageLoadError as exc:
        raise UploadError(str(exc)) from exc
    if float(arr.std()) < 4.0:
        raise UploadError("The image is almost uniform (blank or solid colour). Please upload a photo of your scalp.")
    return arr


def classify(rgb: np.ndarray, res: Resources) -> dict:
    """Embedding -> OOD gate -> healthy check -> independent per-condition match scores -> match level."""
    b = res.bundle
    scorer: deep.MatchScorer = b["match_scorer"]
    emb = res.backbone.embed([rgb])
    similarity = float(scorer.nearest_similarity(emb)[0])
    scores = dict(sorted(zip(scorer.match_classes, map(float, scorer(emb)[0])), key=lambda kv: -kv[1]))
    top_label, top = next(iter(scores.items()))
    p_healthy = float(scorer.healthy_probability(emb)[0])
    condition_threshold = res.condition_thresholds[top_label]
    matching = [label for label, score in scores.items() if score >= res.condition_thresholds[label]]
    if similarity < res.ood_threshold:
        verdict = "ood"
    elif res.healthy_threshold is not None and p_healthy >= res.healthy_threshold:
        verdict = "healthy"
    elif not matching:
        verdict = "no_match"
    else:
        verdict = "match"
    if verdict == 'match' and top_label not in matching:
        top_label = matching[0]
        top = scores[top_label]
        condition_threshold = res.condition_thresholds[top_label]
    confidence = "strong match" if top >= max(condition_threshold, 0.75) else (
        "possible match" if top >= condition_threshold else "weak match"
    )
    return {"status": "ok", "predicted_label": top_label, "class_scores": scores, "top_score": top,
            "p_healthy": p_healthy, "similarity": similarity, "verdict": verdict,
            "confidence_label": confidence, "condition_threshold": condition_threshold,
            "model_id": b["model_id"]}


def analyze(rgb: np.ndarray, res: Resources, *, roi=None, provenance='real', image_id='upload',
            pixel_scale_um_per_px=None, scale_source=None) -> dict:
    """Run the classifier and the existing measurement pipeline on one image."""
    request_id = uuid.uuid4().hex
    stage = 'pipeline'
    try:
        result = analyze_image(rgb, roi, None, res.cfg, provenance=provenance, image_id=image_id,
                               request_id=request_id, pixel_scale_um_per_px=pixel_scale_um_per_px,
                               scale_source=scale_source)
        if result.get('status') == 'failed':
            raise ValueError(result.get('error', 'Pipeline failed'))
        stage = 'deep_classification'
        started = time.perf_counter()
        cls = classify(rgb, res)
        result['timings_s']['deep_embedding_classification'] = time.perf_counter() - started
        result['timings_s']['total'] += result['timings_s']['deep_embedding_classification']
        result['run']['model_id'] = cls['model_id']
    except Exception as exc:
        LOGGER.exception('analysis_failed', extra={'request_id': request_id, 'stage': stage,
                         'model_id': (res.bundle or {}).get('model_id'),
                         'config_id': deep.config_hash(res.cfg), 'failure_category': type(exc).__name__})
        raise UploadError(f"Analysis failed (reference {request_id[:12]}).") from exc
    result["classification"] = {**result["classification"], **cls, "task_mode": "image_classification",
                                "reason": "v2 model: frozen MobileNetV2 embeddings + linear head, per-condition match scores"}
    return {"result": result, "verdict": cls["verdict"], "top_score": cls["top_score"], "p_healthy": cls["p_healthy"],
            "similarity": cls["similarity"], "overlay": _overlay(result)}


def _overlay(result: dict) -> np.ndarray:
    """Hair candidates (rose), flake candidates (cyan) and the counting line (gold) on the analysed image."""
    arrays = result["_arrays"]
    seg = arrays["segmentation"]
    img = overlay_mask(arrays["roi_rgb"], seg["hair"], (236, 72, 120), 0.45)
    img = overlay_mask(img, seg["flake"], (34, 211, 238), 0.75)
    line = arrays["count"].get("line_xyxy")
    if line is not None:
        x0, y0, x1, y1 = (int(round(v)) for v in line)
        thickness = max(2, min(img.shape[:2]) // 250)
        cv2.line(img, (x0, y0), (x1, y1), (250, 204, 21), thickness, cv2.LINE_AA)
    return img
