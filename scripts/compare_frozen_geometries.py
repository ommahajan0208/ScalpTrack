"""Fixed-recipe TRAIN-only geometry comparison; no tuning, calibration or promotion."""

from __future__ import annotations

import argparse
import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd
from embed_dataset import embeddings_path
from threadpoolctl import threadpool_limits

from scalptrack.config import load_config
from scalptrack.deep import LETTERBOX_VERSION, PREPROCESSING_VERSION, PREPROCESSING_VERSIONS
from scalptrack.reliability_metrics import group_weights, metrics
from scalptrack.reliability_training import Recipe, fit_head, prediction_rows, validate_inputs, write_json


def paired_interval(left, right, classes, *, replicates=2000, seed=42):
    """Compress equal-group confusion counts; retain paired whole-group multiplicity."""
    a = left.sort_values('image_id').reset_index(drop=True)
    b = right.sort_values('image_id').reset_index(drop=True)
    identity = ['image_id', 'group_id', 'expected_label']
    if (a.image_id.duplicated().any() or b.image_id.duplicated().any()
            or not a[identity].equals(b[identity]) or a.empty or replicates < 1):
        raise ValueError('Paired nonempty unique IDs, labels and groups required')
    groups = sorted(a.group_id.unique())
    codes = {value: i for i, value in enumerate(classes)}
    group_codes = {value: i for i, value in enumerate(groups)}

    def compress(rows):
        result = np.zeros((len(groups), len(classes), len(classes)))
        np.add.at(result, (rows.group_id.map(group_codes).to_numpy(),
                          rows.expected_label.map(codes).to_numpy(), rows.reported_label.map(codes).to_numpy()),
                  group_weights(rows.group_id))
        return result

    def statistic(matrices):
        support = matrices.sum(axis=2)
        accepted = matrices.sum(axis=1)
        with np.errstate(divide='ignore', invalid='ignore'):
            values = 2 * np.diagonal(matrices, axis1=1, axis2=2) / (support + accepted)
        values[support == 0] = np.nan
        return values.mean(axis=1)

    aa, bb = compress(a), compress(b)
    rng = np.random.default_rng(seed)
    differences = []
    for start in range(0, replicates, 100):
        draws = rng.integers(0, len(groups), (min(100, replicates - start), len(groups)))
        differences.extend(statistic(bb[draws].sum(axis=1)) - statistic(aa[draws].sum(axis=1)))
    valid = np.asarray(differences)
    valid = valid[np.isfinite(valid)]
    return {'replicates': replicates, 'defined_replicates': len(valid), 'seed': seed,
            'lower': float(np.quantile(valid, .025)) if len(valid) == replicates else None,
            'upper': float(np.quantile(valid, .975)) if len(valid) == replicates else None}


def run(frozen, destination):
    cfg = load_config()
    train = pd.read_csv(frozen / 'memberships.csv').query("split_v2 == 'train'").sort_values('image_id')
    source = cfg['datasets']['primary']
    manifest = pd.read_csv(Path(cfg['root']) / cfg['paths']['manifests'] / f'{source}_manifest.csv').set_index('image_id')
    embeddings, cache_digests = {}, {}
    scope = hashlib.sha256('\n'.join(sorted(train.image_id)).encode()).hexdigest()[:16]
    for geometry in PREPROCESSING_VERSIONS:
        path = embeddings_path(cfg, source, geometry)
        path = path.with_name(f'{path.stem}_scope_{scope}{path.suffix}')
        cache_digests[geometry] = hashlib.sha256(path.read_bytes()).hexdigest()
        with np.load(path, allow_pickle=False) as data:
            ids = data['image_id'].astype(str)
            if (len(set(ids)) != len(ids) or set(ids) != set(train.image_id)
                    or list(data['file_hash']) != manifest.loc[ids, 'file_hash'].tolist()):
                raise ValueError('TRAIN cache content does not match preserved manifest')
            embeddings[geometry] = (ids, data['emb'].astype(np.float32))
    identity, protocol, rows, folds, matrices = validate_inputs(frozen, embeddings)
    recipe = Recipe('logistic_regression', .03, 'existing_image_class_balanced')
    destination.mkdir(parents=True, exist_ok=False)
    write_json(destination / 'intent.json', {
        'schema': 'fixed-geometry-comparison.v1', 'protocol_digest': identity['protocol_digest'],
        'recipe': {'head': recipe.head, 'C': recipe.C, 'weighting': recipe.weighting},
        'scope': 'fixed_recipe_TRAIN_outer_folds_no_hyperparameter_selection_no_calibration',
        'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'cache_sha256': cache_digests, 'seeds': protocol['seeds'], 'promoted': False,
        'original_GATE_003': 'not_evaluated_full_nested_calibrated_candidate_required'})
    classes = sorted(rows.canonical_label.unique())
    predictions, results = [], []
    started = time.perf_counter()
    with threadpool_limits(limits=2):
        for seed in protocol['seeds']:
            for outer, part in folds[folds.seed.eq(seed)].groupby('outer_fold'):
                assignment = part.set_index('image_id').reindex(rows.image_id)
                fit = np.flatnonzero(assignment.role.eq('outer_fit'))
                held = np.flatnonzero(assignment.role.eq('outer_evaluation'))
                if set(rows.iloc[fit].group_id) & set(rows.iloc[held].group_id):
                    raise ValueError('Group leakage across outer folds')
                for geometry, matrix in matrices.items():
                    model = fit_head(recipe, matrix[fit], rows.iloc[fit], seed)
                    predictions.append(prediction_rows(model, matrix[held], rows.iloc[held],
                                                       seed=int(seed), outer_fold=int(outer), geometry=geometry))
                pd.concat(predictions).to_json(destination / 'predictions.jsonl', orient='records', lines=True)
                print(f'[fixed geometry] seed={seed} outer={outer} complete', flush=True)
            seed_rows = pd.concat(predictions).query('seed == @seed')
            a = seed_rows[seed_rows.geometry.eq(PREPROCESSING_VERSION)]
            b = seed_rows[seed_rows.geometry.eq(LETTERBOX_VERSION)]
            summaries = {geometry: metrics(data, classes, weighting='equal_group', include_curve=False)
                         for geometry, data in [(PREPROCESSING_VERSION, a), (LETTERBOX_VERSION, b)]}
            results.append({'seed': int(seed), 'metrics': summaries,
                            'letterbox_minus_center_macro_f1': summaries[LETTERBOX_VERSION]['macro_f1'] - summaries[PREPROCESSING_VERSION]['macro_f1'],
                            'paired_group_interval': paired_interval(a, b, classes)})
            write_json(destination / 'partial_report.json', results)
    write_json(destination / 'report.json', {'status': 'completed_fixed_recipe_exploratory_comparison',
        'per_seed': results, 'elapsed_s': time.perf_counter() - started, 'promoted': False,
        'original_GATE_003': 'not_evaluated_full_nested_calibrated_candidate_required',
        'qualified_review': 'pending', 'independent_confirmation': 'not_part_of_this_training_only_comparison'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frozen', type=Path, default=Path('outputs/results/reliability/phase3/protocol'))
    parser.add_argument('--destination', type=Path, default=Path('outputs/results/reliability/phase4/fixed_geometry_20261221'))
    args = parser.parse_args()
    run(args.frozen, args.destination)
