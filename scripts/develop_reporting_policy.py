"""Freeze Phase 5 intent, score development images, and save research policies.

Requires a completed Phase 4 frozen research candidate. Never reads test or sealed
confirmation images and never writes the active model. Use --prepare-only to
record missing dependencies without fitting or reading development images.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from embed_dataset import load_or_compute

from scalptrack import deep
from scalptrack.config import load_config
from scalptrack.io_utils import array_sha256, load_image, map_roi
from scalptrack.reliability_policy import SCORE_FAMILIES, apply_policy, develop_family, select_family
from scalptrack.reliability_protocol import load_frozen
from scalptrack.reliability_scoring import fit_reference_scorer
from scalptrack.reliability_training import feature_matrix, write_json


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(cfg, frozen, destination, *, candidate_path=None, external_manifest=None, image_root=None, prepare_only=False):
    identity, protocol = load_frozen(frozen)
    root = Path(cfg['root'])
    definition = root / 'configs/reporting_policy.yaml'
    settings = yaml.safe_load(definition.read_text(encoding='utf-8'))
    # The implementation deliberately supports this preregistered recipe only.
    if settings != {
        'schema_version': 'reporting-development.v1', 'score_families': list(SCORE_FAMILIES), 'seed': 17,
        'legacy_reference': {'head': 'logistic_regression', 'C': .03, 'weighting': 'existing_image_class_balanced',
                             'similarity_weights': [0., 10., 20.], 'folds': 3},
        'class_targets': {'precision_min': .80, 'fpr_max': .10, 'accepted_groups_min': 5},
        'ood_negative_false_report_max': .10, 'negative_kinds_required': ['healthy', 'non_scalp'],
        'domains': ['full_image', 'roi'], 'selection': ['eligible_class_macro_recall', 'selective_accuracy', 'calibrated_head'],
        'healthy_reporting': False, 'promotion': False}:
        raise ValueError('Policy definition differs from the implemented preregistration')
    if destination.exists():
        raise FileExistsError('Destination must be new; evidence is never overwritten')
    destination.mkdir(parents=True)
    write_json(destination / 'intent.json', {
        'protocol_digest': identity['protocol_digest'], 'settings': settings,
        'definition_sha256': sha(definition), 'config_hash': deep.config_hash(cfg),
        'candidate_sha256': sha(candidate_path) if candidate_path else None,
        'external_manifest_sha256': sha(external_manifest) if external_manifest else None,
        'prepare_only': prepare_only, 'promoted': False,
        'sources': {str(p.relative_to(root)): sha(p) for p in [Path(__file__).resolve(),
            root / 'src/scalptrack/reliability_policy.py', root / 'src/scalptrack/reliability_scoring.py',
            root / 'src/scalptrack/decision_policy.py', root / 'src/scalptrack/deep.py',
            root / 'src/scalptrack/reliability_training.py', root / 'src/scalptrack/reliability_metrics.py',
            root / 'src/scalptrack/io_utils.py', root / 'scripts/embed_dataset.py', root / 'app/engine.py']}})
    if prepare_only:
        write_json(destination / 'status.json', {'status': 'pending_frozen_phase4_candidate_and_qualified_development_data',
                   'measured_improvement': None, 'promoted': False})
        return
    if candidate_path is None:
        raise ValueError('Completed frozen Phase 4 --candidate is required')
    candidate = joblib.load(candidate_path)
    if (candidate.get('artifact_type') != 'research_calibrated_head.v1' or candidate.get('fit_scope') != 'train_only'
            or candidate.get('protocol_digest') != identity['protocol_digest'] or candidate.get('policy') is not None):
        raise ValueError('Expected frozen TRAIN-only Phase 4 candidate with the same protocol')
    provenance = candidate.get('provenance', {})
    if provenance.get('config_sha256') != deep.config_hash(cfg) or provenance.get('weights_sha256') != cfg['deep']['weights_sha256']:
        raise ValueError('Candidate configuration/weights differ from development runtime')
    members = pd.read_csv(frozen / 'memberships.csv')
    train = members[members.split_v2 == 'train'].sort_values('image_id').reset_index(drop=True)
    rows = members[members.split_v2 == 'validation'].copy()
    rows['role'], rows['roi_domain'], rows['source'], rows['negative_kind'] = 'validation', 'full_image', cfg['datasets']['primary'], None
    base = root / cfg['datasets']['sources'][cfg['datasets']['primary']]['dir']
    rows['image_path'] = rows.relative_path.map(lambda p: str(base / p))
    if external_manifest:
        external = pd.read_csv(external_manifest)
        if image_root is None or set(external.acquisition_role) != {'external_development'}:
            raise ValueError('Only external development data with --image-root allowed')
        if (set(external.image_id) & set(members.image_id) or set(external.group_id) & set(members.group_id)):
            raise ValueError('External identity/copy groups overlap the frozen corpus')
        external['canonical_label'], external['role'] = external.mapped_label, 'external_development'
        external['roi_domain'] = external.roi_domain.replace({'manually_annotated_roi': 'roi'})
        external['image_path'] = external.relative_path.map(lambda p: str(image_root / p))
        rows = pd.concat([rows, external], ignore_index=True)
    rows = rows.rename(columns={'canonical_label': 'expected_label'}).sort_values('image_id').reset_index(drop=True)
    if rows.image_id.duplicated().any() or set(rows.group_id) & set(train.group_id):
        raise ValueError('Unique development images disjoint from TRAIN required')
    rows.drop(columns='image_path').to_csv(destination / 'development_membership.csv', index=False)
    geometry = candidate['preprocessing_version']
    ids, embeddings = load_or_compute(cfg, cfg['datasets']['primary'], preprocessing_version=geometry, image_ids=train.image_id.tolist())
    lookup = dict(zip(ids, embeddings))
    train_emb = np.stack([lookup[i] for i in train.image_id])
    recipe = {k: settings['legacy_reference'][k] for k in ('head', 'C', 'weighting')}
    reference, recipe_report = fit_reference_scorer(train_emb, train, recipe, seed=settings['seed'],
                                                  weights=settings['legacy_reference']['similarity_weights'])
    write_json(destination / 'reference_recipe.json', recipe_report)
    joblib.dump(reference, destination / 'reference_scorer.joblib')
    sys.path.insert(0, str(root))
    from app.engine import decode_upload
    backbone = deep.Backbone(root / cfg['deep']['weights_path'], cfg['deep']['weights_sha256'],
                             cfg['deep'].get('torch_threads'), preprocessing_version=geometry)
    embedded, inputs = [], []
    for row in rows.itertuples():
        path = Path(row.image_path)
        source_bytes = path.read_bytes()
        rgb = decode_upload(source_bytes)
        decoded_shape = list(rgb.shape)
        native_shape = load_image(path).rgb.shape
        transform = map_roi(native_shape, rgb.shape, None)
        bbox = getattr(row, 'bbox_xyxy', None)
        if isinstance(bbox, str) and bbox.strip():
            if (row.roi_domain != 'roi' or getattr(row, 'review_status', None) != 'qualified_reviewed'
                    or not isinstance(getattr(row, 'reviewer', None), str) or not row.reviewer.strip()
                    or not isinstance(getattr(row, 'annotation_provenance', None), str) or not row.annotation_provenance.strip()):
                raise ValueError('ROI records require qualified review and explicit ROI domain')
            transform = map_roi(native_shape, rgb.shape, tuple(json.loads(bbox)))
            x0, y0, x1, y1 = transform['normalized_roi_xyxy']
            rgb = rgb[y0:y1, x0:x1]
        elif row.roi_domain == 'roi':
            raise ValueError('ROI domain requires explicit native bbox')
        if min(rgb.shape[:2]) < 128:
            raise ValueError('Development ROI below classification minimum')
        effective_roi = transform['normalized_roi_xyxy']
        effective_domain = 'full_image' if effective_roi == [0, 0, decoded_shape[1], decoded_shape[0]] else 'roi'
        rows.at[row.Index, 'roi_domain'] = effective_domain
        inputs.append({'source_sha256': hashlib.sha256(source_bytes).hexdigest(),
                       'decoded_shape': decoded_shape, 'effective_roi_xyxy': effective_roi,
                       'roi_sha256': array_sha256(rgb), 'roi_shape': list(rgb.shape),
                       'preprocessing_version': geometry, 'coordinate_transform': transform})
        embedded.append(backbone.embed([rgb])[0])
    rows['classification_input'] = inputs
    development_emb = np.stack(embedded)
    similarities = reference.nearest_similarity(development_emb)
    families = {
        'legacy_match': (reference.match_classes, reference(development_emb)),
        'calibrated_head': (candidate['estimator'].classes_, candidate['estimator'].predict_proba(feature_matrix(development_emb, rows.group_id)))}
    classes = candidate['classes']
    results = {}
    for name, (labels, values) in families.items():
        data = rows.drop(columns='image_path').copy()
        data['similarity'] = similarities
        data['scores'] = [dict(zip(map(str, labels), map(float, scores))) for scores in values]
        data.to_json(destination / f'{name}_scores.jsonl', orient='records', lines=True)
        results[name] = develop_family(data, classes, name, excluded_groups=train.group_id)
        for domain, policy in results[name]['domain_policies'].items():
            predicted = apply_policy(data[data.roi_domain == domain], policy)
            predicted.to_json(destination / f'{name}_{domain}_decisions.jsonl', orient='records', lines=True)
    report = select_family(results)
    from scalptrack.model_release import digest
    report['decision_membership_digest'] = digest(rows[['image_id', 'group_id', 'roi_domain']].sort_values('image_id').to_dict('records'))
    report.update(candidate_sha256=sha(candidate_path), reference_sha256=sha(destination / 'reference_scorer.joblib'),
                  protocol_digest=identity['protocol_digest'], policy_definition_sha256=sha(definition),
                  limitations=['Development selection estimates only; independent confirmation required.',
                               'Legacy self-referenced v3 scores are historical evidence only and are excluded from selection.'])
    write_json(destination / 'report.json', report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--frozen', type=Path, required=True)
    parser.add_argument('--destination', type=Path, required=True)
    parser.add_argument('--candidate', type=Path)
    parser.add_argument('--external-manifest', type=Path)
    parser.add_argument('--image-root', type=Path)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    run(load_config(args.config), args.frozen, args.destination, candidate_path=args.candidate,
        external_manifest=args.external_manifest, image_root=args.image_root, prepare_only=args.prepare_only)
    print(f'Phase 5 evidence: {args.destination}; promoted=False')


if __name__ == '__main__':
    main()
