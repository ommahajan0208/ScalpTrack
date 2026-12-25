"""Offline v4 contract and atomic active-artifact selection. V3 evidence stays intact."""

from __future__ import annotations

import hashlib
import json
import math
import os
import uuid
from pathlib import Path

import joblib
import numpy as np

from scalptrack import deep
from scalptrack.decision_policy import POLICY_VERSION

RELEASE_SOURCES = (
    'scripts/release_reliability.py', 'src/scalptrack/reliability_release.py',
    'src/scalptrack/model_release.py', 'src/scalptrack/reliability_metrics.py',
    'src/scalptrack/deep.py', 'src/scalptrack/decision_policy.py', 'app/engine.py',
)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_digests():
    root = Path(__file__).resolve().parents[2]
    return {name: sha(root / name) for name in RELEASE_SOURCES}


def inference_fingerprint(cfg):
    # These affect pixels, measurements or inference; paths, training and UI do not.
    keys = ('image', 'quality', 'filters', 'edges', 'segmentation', 'measurement', 'measurements',
            'texture', 'pyramids', 'face', 'face_roi', 'scale', 'stereo')
    values = {k: cfg[k] for k in keys if k in cfg}
    values['deep'] = {k: v for k, v in cfg['deep'].items() if k not in ('weights_path', 'torch_threads')}
    return digest(values)


def model_content_identity(bundle):
    # Serialization memo tables/layout can change on a joblib round-trip. Hash
    # canonical estimator state and array content, independent of object aliases.
    def content(value):
        if isinstance(value, np.ndarray):
            data = (content(value.tolist()) if value.dtype.hasobject else
                    hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest())
            return {'array_dtype': str(value.dtype), 'shape': list(value.shape), 'data': data}
        if isinstance(value, np.generic):
            return content(value.item())
        if isinstance(value, np.dtype):
            return {'dtype': str(value)}
        if isinstance(value, dict):
            return {str(k): content(v) for k, v in sorted(value.items(), key=lambda item: str(item[0]))}
        if isinstance(value, (list, tuple)):
            return [content(v) for v in value]
        if isinstance(value, type):
            return {'type': f'{value.__module__}.{value.__qualname__}'}
        if value is None or type(value) in (str, bool, int):
            return value
        if type(value) is float:
            return value if math.isfinite(value) else {'float': str(value)}
        if hasattr(value, '__dict__'):
            return {'class': f'{type(value).__module__}.{type(value).__qualname__}', 'state': content(vars(value))}
        raise ValueError(f'Unsupported model state type: {type(value).__name__}')
    return digest(content([bundle['model'], bundle['match_scorer']]))


def validate_v4(bundle, cfg=None):
    required = {'bundle_version', 'model_id', 'backbone', 'classes', 'model', 'match_scorer',
                'deep_runtime', 'preprocessing_version', 'expected_input_format', 'score_type',
                'score_recipe', 'reporting_policy', 'model_content_sha256', 'grouping_provenance',
                'inference_config_sha256', 'training_protocol_digest', 'calibration_manifest_digest',
                'decision_manifest_digest', 'data_role_digests'}
    if missing := required - set(bundle):
        raise ValueError(f'Invalid v4 metadata; missing {sorted(missing)}')
    for key in ('model_content_sha256', 'inference_config_sha256', 'training_protocol_digest',
                'calibration_manifest_digest', 'decision_manifest_digest'):
        value = bundle[key]
        if not isinstance(value, str) or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
            raise ValueError(f'Invalid v4 digest: {key}')
    roles = bundle['data_role_digests']
    if set(roles) != {'fit', 'calibration', 'decision', 'historical', 'confirmation'}:
        raise ValueError('Explicit v4 data-role digests required')
    if any(not isinstance(v, str) or len(v) != 64 or any(c not in '0123456789abcdef' for c in v) for v in roles.values()):
        raise ValueError('Invalid v4 data-role digest')
    if (bundle['calibration_manifest_digest'] != roles['calibration']
            or bundle['decision_manifest_digest'] != roles['decision']):
        raise ValueError('V4 manifest digests disagree')
    if cfg is not None and bundle['inference_config_sha256'] != inference_fingerprint(cfg):
        raise ValueError('V4 inference configuration fingerprint mismatch')
    if bundle['model_content_sha256'] != model_content_identity(bundle):
        raise ValueError('V4 model content identity mismatch')
    if bundle['backbone'] != deep.BACKBONE or bundle['deep_runtime'] != deep.runtime_compatibility():
        raise ValueError('Incompatible v4 backbone/runtime')
    if bundle['preprocessing_version'] not in deep.PREPROCESSING_VERSIONS:
        raise ValueError('Unsupported v4 preprocessing')
    if bundle['expected_input_format'] != {'color_order': 'RGB', 'dtype': 'uint8', 'shape': ['H', 'W', 3]}:
        raise ValueError('Invalid v4 input format')
    classes = bundle['classes']
    if (not classes or len(set(classes)) != len(classes) or list(bundle['model'].classes_) != classes
            or list(bundle['match_scorer'].match_classes) != classes):
        raise ValueError('V4 model/reference class order mismatch')
    if (not callable(getattr(bundle['model'], 'predict_proba', None))
            or not callable(bundle['match_scorer'])
            or not callable(getattr(bundle['match_scorer'], 'nearest_similarity', None))
            or not callable(getattr(bundle['match_scorer'], 'healthy_probability', None))):
        raise ValueError('V4 estimator/reference inference methods unavailable')
    if (bundle['score_type'] not in ('calibrated_head', 'legacy_match')
            or not isinstance(bundle['score_recipe'], dict) or not bundle['score_recipe']
            or not isinstance(bundle['grouping_provenance'], dict) or not bundle['grouping_provenance']):
        raise ValueError('Explicit v4 score recipe and grouping provenance required')
    policy = bundle['reporting_policy']
    if (policy.get('version') != POLICY_VERSION or policy.get('score_type') != bundle['score_type']
            or policy.get('healthy_reporting') is not False or type(policy.get('research_only')) is not bool
            or set(policy.get('domain_policies', {})) != {'full_image', 'roi'}):
        raise ValueError('Invalid v4 reporting policy')
    for domain, rules in policy['domain_policies'].items():
        if (rules.get('version') != POLICY_VERSION or rules.get('score_type') != bundle['score_type']
                or rules.get('healthy_reporting') is not False or set(rules.get('classes', {})) != set(classes)
                or set(rules.get('domains', {})) != {domain}):
            raise ValueError('Invalid v4 domain policy')
        for spec in rules['classes'].values():
            enabled, threshold = spec.get('enabled'), spec.get('threshold')
            if (type(enabled) is not bool or (not enabled and threshold is not None)
                    or (enabled and (type(threshold) not in (int, float)
                                     or not math.isfinite(threshold) or not 0 <= threshold <= 1))):
                raise ValueError('Invalid v4 enabled flag/threshold')
        support = rules['domains'][domain]
        cutoff = support.get('ood_threshold')
        if (type(support.get('supported')) is not bool
                or (support['supported'] and (type(cutoff) not in (int, float)
                                              or not math.isfinite(cutoff) or not -1 <= cutoff <= 1))):
            raise ValueError('Invalid v4 ROI-domain/OOD support')


def model_directory(cfg):
    return Path(cfg['root']) / cfg['paths']['models'] / cfg['datasets']['primary']


def resolve_active(cfg):
    """An absent pointer preserves legacy selection; a corrupt pointer never falls back."""
    base = model_directory(cfg).resolve()
    pointer = base / 'active_model.json'
    if not pointer.exists():
        return base / 'deep_bundle.joblib'
    selected = json.loads(pointer.read_text(encoding='utf-8'))
    path = (base / selected['path']).resolve()
    if not path.is_relative_to(base) or not path.is_file() or sha(path) != selected['sha256']:
        raise ValueError('Active-model pointer path/content mismatch')
    return path


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(f'{path.name}.{uuid.uuid4().hex}.pending')
    try:
        with temporary.open('x', encoding='utf-8') as stream:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def save_candidate(bundle, cfg, destination):
    deep.validate_bundle(bundle, cfg)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    path = destination / 'bundle.joblib'
    joblib.dump(bundle, path)
    deep.validate_bundle(joblib.load(path), cfg)
    metadata = {k: v for k, v in bundle.items() if k not in ('model', 'match_scorer')}
    atomic_json(destination / 'bundle.json', {**metadata, 'artifact_sha256': sha(path)})
    return path


def promote(cfg, candidate, report_path):
    """Only a completed report bound to these exact candidate bytes can switch selection."""
    base = model_directory(cfg).resolve()
    candidate = Path(candidate).resolve()
    if not candidate.is_relative_to(base):
        raise ValueError('Candidate must be saved inside the model directory')
    bundle = joblib.load(candidate)
    deep.validate_bundle(bundle, cfg)
    report = json.loads(Path(report_path).read_text(encoding='utf-8'))
    required = {f'GATE-00{i}' for i in range(1, 8)}
    if (bundle['bundle_version'] != '4.0' or report.get('candidate_sha256') != sha(candidate)
            or report.get('status') != 'passed' or set(report.get('gates', {})) != required
            or report.get('sources') != source_digests()
            or any(report['gates'][gate].get('status') != 'passed' for gate in required)
            or report.get('frozen_contract_digest') != digest({k: bundle[k] for k in (
                'model_content_sha256', 'preprocessing_version', 'reporting_policy', 'data_role_digests',
                'inference_config_sha256', 'training_protocol_digest')})):
        raise ValueError('Promotion blocked: required gates missing, failed, inconclusive or mismatched')
    previous = resolve_active(cfg)
    record = {'path': candidate.relative_to(base).as_posix(), 'sha256': sha(candidate),
              'report_sha256': sha(report_path)}
    # Save immutable rollback evidence before changing the one active pointer.
    rollback = base / f'rollback-{uuid.uuid4().hex}.json'
    atomic_json(rollback, {'path': previous.relative_to(base).as_posix(), 'sha256': sha(previous)})
    atomic_json(base / 'active_model.json', record)
    return rollback


def rollback(cfg, record):
    base = model_directory(cfg).resolve()
    selected = json.loads(Path(record).read_text(encoding='utf-8'))
    target = (base / selected['path']).resolve()
    if not target.is_relative_to(base) or sha(target) != selected['sha256']:
        raise ValueError('Rollback artifact path/content mismatch')
    deep.validate_bundle(joblib.load(target), cfg)
    atomic_json(base / 'active_model.json', selected)
