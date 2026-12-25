"""Run bounded Phase 4 research experiments without reading validation/test images.

Example (use the supported project environment):
  python scripts/train_reliability.py --frozen outputs/results/reliability/phase3/protocol \
      --destination outputs/results/reliability/phase4/run1
"""

from __future__ import annotations

import argparse
import hashlib
import platform
from importlib.metadata import version
from pathlib import Path

import pandas as pd
from embed_dataset import load_or_compute

from scalptrack.config import load_config, project_path
from scalptrack.deep import PREPROCESSING_VERSIONS, config_hash
from scalptrack.reliability_protocol import load_frozen
from scalptrack.reliability_training import run_experiment, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--frozen', type=Path, required=True)
    parser.add_argument('--destination', type=Path, required=True)
    parser.add_argument('--reviewed-rois', type=Path, help='Qualified TRAIN-only native ROI/lesion annotations CSV')
    parser.add_argument('--prepare-only', action='store_true', help='Freeze run intent and estimate fit count; no embeddings or training')
    args = parser.parse_args()
    if args.destination.exists():
        parser.error('Destination must be new; experiment evidence is never overwritten')
    cfg = load_config(args.config)
    identity, protocol = load_frozen(args.frozen)
    members = pd.read_csv(args.frozen / 'memberships.csv')
    train = members[members.split_v2 == 'train'].sort_values('image_id')
    probes = None
    if args.reviewed_rois:
        from scalptrack.reliability_probes import ReviewedROIProbes
        probes = ReviewedROIProbes(cfg, pd.read_csv(args.reviewed_rois), members)
    provenance = {'config_sha256': config_hash(cfg), 'weights_sha256': cfg['deep']['weights_sha256'],
                  'source_manifest_sha256': hashlib.sha256(project_path(cfg, 'manifests',
                      f"{cfg['datasets']['primary']}_manifest.csv").read_bytes()).hexdigest(),
                  'python': platform.python_version(),
                  'roi_annotations_sha256': hashlib.sha256(args.reviewed_rois.read_bytes()).hexdigest() if args.reviewed_rois else None,
                  'packages': {p: version(p) for p in ('numpy', 'pandas', 'scikit-learn', 'torch', 'torchvision', 'joblib')},
                  'source_sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in
                                    [Path(__file__), Path('src/scalptrack/reliability_training.py'),
                                     Path('src/scalptrack/deep.py'), Path('scripts/embed_dataset.py'),
                                     Path('src/scalptrack/reliability_probes.py'),
                                     Path('src/scalptrack/reliability_protocol.py'),
                                     Path('src/scalptrack/reliability_metrics.py'), Path('src/scalptrack/cache_utils.py')]}}
    # Persist intent BEFORE embedding computation as well as before fitting.
    intent_path = args.destination.with_name(args.destination.name + '_intent.json')
    if intent_path.exists():
        parser.error(f'Run intent already exists: {intent_path}; choose a new destination')
    args.destination.parent.mkdir(parents=True, exist_ok=True)
    fold_counts = identity['fold_counts']
    candidate_count = sum(len(protocol['candidates'][k]) for k in
                          ('logistic_regression_C', 'linear_svc_C')) * len(protocol['candidates']['weighting'])
    family_sizes = [len(protocol['candidates'][k]) for k in ('logistic_regression_C', 'linear_svc_C')]
    fit_estimates = []
    for family_size in (min(family_sizes), max(family_sizes)):
        nested = sum(c['inner_folds'] * (candidate_count + 2 * family_size) + candidate_count + 8 for c in fold_counts)
        final = len(protocol['seeds']) * protocol['inner_folds'] * (candidate_count + family_size) + 3
        fit_estimates.append(nested + final)
    write_json(intent_path, {'protocol_digest': identity['protocol_digest'], 'provenance': provenance,
                            'training_images': len(train), 'training_groups': train.group_id.nunique(),
                            'seeds': protocol['seeds'], 'geometries': list(PREPROCESSING_VERSIONS),
                            'candidates_per_inner_fold': candidate_count,
                            'estimated_estimator_fits_min_max': fit_estimates,
                            'data_review': 'pending_qualified_review_no_promotion',
                            'optional_fine_tuning': 'not_requested_no_separate_compute_budget',
                            'prepare_only': args.prepare_only})
    if args.prepare_only:
        print(intent_path)
        return
    embeddings = {geometry: load_or_compute(cfg, cfg['datasets']['primary'], preprocessing_version=geometry,
                                           image_ids=train.image_id.tolist()) for geometry in PREPROCESSING_VERSIONS}
    report = run_experiment(args.frozen, args.destination, embeddings, provenance=provenance, roi_probes=probes)
    print(f"Research candidate saved: {args.destination}; GATE-003 passed={report['GATE-003']['passed']}; promoted=False")


if __name__ == '__main__':
    main()
