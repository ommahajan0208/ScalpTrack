"""Inference layer for the web app: a thin wrapper around the existing ScalpTrack pipeline.

Nothing here invents results. The condition prediction comes from the saved v2 model
(frozen MobileNetV2 embeddings + linear head, ``scripts/train_deep.py``); hair
measurements come from ``scalptrack.pipeline.analyze_image``.

Reporting checks input eligibility, OOD similarity, class thresholds and ambiguity.
Only a singleton accepted class has a public label. Existing v3 score production
remains an explicitly marked research comparator pending independent validation.
"""

from __future__ import annotations

import hashlib
import io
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
from scalptrack.decision_policy import POLICY_VERSION, decide, legacy_policy  # noqa: E402
from scalptrack.io_utils import ImageLoadError, array_sha256, file_sha256, map_roi  # noqa: E402
from scalptrack.io_utils import decode_upload as _decode_upload  # noqa: E402
from scalptrack.logging_utils import configure_logging  # noqa: E402
from scalptrack.model_release import digest, resolve_active  # noqa: E402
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
    model_artifact_sha256: str = ""
    preprocessing_version: str = deep.PREPROCESSING_VERSION
    policy_id: str = POLICY_VERSION


def resource_identity(config_path: str | Path | None = None) -> tuple[str, str | None, str | None]:
    """Content identity for resource caching, checked on every app rerun."""
    cfg = load_config(config_path)
    try:
        model = resolve_active(cfg)
    except (OSError, ValueError, KeyError):
        model = Path(cfg['root']) / '__invalid_active_pointer__'
    weights = Path(cfg["root"]) / cfg["deep"]["weights_path"]

    def digest_or_missing(path):
        try:
            return file_sha256(path)
        except OSError:
            return None  # load_resources supplies the actionable error

    return deep.config_hash(cfg), digest_or_missing(model), digest_or_missing(weights)


def load_resources(config_path: str | Path | None = None, *, model_path=None) -> Resources:
    """Load the configuration, the v2 model bundle, its thresholds and the frozen backbone."""
    cfg = load_config(config_path)
    try:
        path = Path(model_path) if model_path is not None else resolve_active(cfg)
    except (OSError, ValueError, KeyError) as exc:
        return Resources(cfg, None, None, None, None, model_error=f'Invalid active-model selection: {exc}')
    if not path.is_file():
        return Resources(cfg, None, None, None, None, model_error=(
            f"No trained model at {path}. Run: python scripts/embed_dataset.py, then python scripts/train_deep.py"))
    try:
        model_bytes = path.read_bytes()
        model_digest = hashlib.sha256(model_bytes).hexdigest()
        bundle = joblib.load(io.BytesIO(model_bytes))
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
        backbone = deep.Backbone(weights, cfg["deep"]["weights_sha256"], cfg["deep"].get("torch_threads"),
                                 preprocessing_version=bundle['preprocessing_version'])
    except Exception as exc:
        return Resources(cfg, None, None, None, None, model_error=f"Deep runtime is unavailable: {exc}")
    return Resources(
        cfg=cfg,
        bundle=bundle,
        threshold=float(bundle.get("match_level", 0)),
        healthy_threshold=float(bundle["healthy_threshold"]) if bundle.get("healthy_label") else None,
        ood_threshold=float(bundle.get("ood_similarity_threshold", 0)),
        test_metrics=report.get("after_embedding_head_v2_split") if bundle['bundle_version'] == '3.0' else None,
        report=report if bundle['bundle_version'] == '3.0' else {},
        backbone=backbone,
        condition_thresholds={k: float(v) for k, v in bundle.get("condition_thresholds", {}).items()},
        model_artifact_sha256=model_digest,
        preprocessing_version=bundle["preprocessing_version"],
        policy_id=(f"{POLICY_VERSION}:{digest(bundle['reporting_policy'])}"
                   if bundle['bundle_version'] == '4.0' else f"{POLICY_VERSION}:{deep.config_hash(cfg)}"),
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


def classify(rgb: np.ndarray, res: Resources, *, domain='full_image') -> dict:
    """Produce scores independently, then apply the shared abstention policy."""
    b = res.bundle
    scorer: deep.MatchScorer = b["match_scorer"]
    emb = res.backbone.embed([rgb])
    similarity = float(scorer.nearest_similarity(emb)[0])
    is_v4 = b.get('bundle_version') == '4.0'
    if is_v4 and b['score_type'] == 'calibrated_head':
        from scalptrack.reliability_training import feature_matrix
        values = b['model'].predict_proba(feature_matrix(emb, np.array(['inference'])))[0]
        labels = b['classes']
    else:
        values, labels = scorer(emb)[0], scorer.match_classes
    scores = dict(sorted(zip(labels, map(float, values)), key=lambda kv: -kv[1]))
    p_healthy = float(scorer.healthy_probability(emb)[0])
    policy = (b['reporting_policy']['domain_policies'][domain] if is_v4
              else legacy_policy(res.condition_thresholds, res.ood_threshold))
    decision = decide(scores, {'similarity': similarity}, {'eligible': True, 'domain': domain}, policy)
    head_label = None
    if 'model' in b:
        if is_v4:
            from scalptrack.reliability_training import feature_matrix
            head_input = feature_matrix(emb, np.array(['inference']))
        else:
            head_input = emb
        head_scores = b['model'].predict_proba(head_input)[0]
        head_label = str(b['model'].classes_[int(np.argmax(head_scores))])
    return {**decision, 'status': 'unavailable' if decision['verdict'] == 'unavailable' else 'ok',
            'research_head_label': head_label,
            'class_scores': scores, 'p_healthy': p_healthy, 'similarity': similarity,
            'score_type': policy['score_type'], 'research_only': policy.get('research_only', True),
            'reporting_policy': policy,
            'historical_threshold_support': b.get('threshold_calibration', {}),
            'score_semantics': ('Calibrated dataset-label probabilities; not clinical disease probabilities'
                                if is_v4 and b['score_type'] == 'calibrated_head' else
                                'Research reference percentiles; not disease probabilities or a validated confidence scale'),
            'model_id': b['model_id']}


def analyze(rgb: np.ndarray, res: Resources, *, roi=None, provenance='real', image_id='upload',
            pixel_scale_um_per_px=None, scale_source=None, coordinate_transform=None) -> dict:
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
        roi_rgb = result['_arrays']['roi_rgb']
        transform = coordinate_transform or map_roi(rgb.shape, rgb.shape, roi)
        if (transform['normalized_shape'] != list(rgb.shape)
                or transform['normalized_roi_xyxy'] != result['roi_xyxy']
                or transform != map_roi(transform['original_shape'], rgb.shape, transform['original_roi_xyxy'])):
            raise ValueError('ROI coordinate transform does not match the analyzed pixels')
        scope = 'full_image' if result['roi_xyxy'] == [0, 0, rgb.shape[1], rgb.shape[0]] else 'roi'
        input_metadata = {
            'effective_roi_xyxy': result['roi_xyxy'], 'decoded_image_shape': list(rgb.shape),
            'roi_shape': list(roi_rgb.shape), 'roi_sha256': array_sha256(roi_rgb),
            'preprocessing_version': res.preprocessing_version, 'scope': scope,
            'network_preprocessing': ('Resize with ImageNet-mean letterbox to 224; entire ROI is seen'
                                     if res.preprocessing_version == deep.LETTERBOX_VERSION else
                                     'ImageNet resize short side to 256 then center crop to 224; only part of the ROI is seen'),
            'coordinate_transform': transform,
        }
        started = time.perf_counter()
        if min(roi_rgb.shape[:2]) < MIN_SIDE_PX:
            reason = f'Classification requires a crop with minimum side {MIN_SIDE_PX}px'
            decision = decide({}, {}, {'eligible': False, 'domain': scope, 'reason': reason},
                              {'version': POLICY_VERSION})
            cls = {**decision, 'status': 'unavailable',
                   'class_scores': {}, 'top_score': None, 'p_healthy': None, 'similarity': None,
                   'model_id': (res.bundle or {}).get('model_id'),
                   'reason': reason}
        else:
            cls = classify(roi_rgb, res, domain=scope)
            cls['reason'] = f"Model {(res.bundle or {}).get('model_id')}: frozen MobileNetV2 research scores"
            if cls['verdict'] == 'unavailable':
                cls['reason'] = cls['rejection_reason']
        cls.update(input=input_metadata, research_mode=cls.get('research_only', True),
                   model_artifact_sha256=res.model_artifact_sha256, policy_id=res.policy_id)
        if scope == 'roi' and (res.bundle or {}).get('bundle_version') != '4.0':
            cls['reason'] += '; ROI research mode: existing thresholds have not been validated on crops'
        result['timings_s']['deep_embedding_classification'] = time.perf_counter() - started
        result['timings_s']['total'] += result['timings_s']['deep_embedding_classification']
        result['run']['model_id'] = cls['model_id']
    except Exception as exc:
        LOGGER.exception('analysis_failed', extra={'request_id': request_id, 'stage': stage,
                         'model_id': (res.bundle or {}).get('model_id'),
                         'config_id': deep.config_hash(res.cfg), 'failure_category': type(exc).__name__})
        raise UploadError(f"Analysis failed (reference {request_id[:12]}).") from exc
    result["classification"] = {**result["classification"], **cls, "task_mode": "image_classification"}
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
