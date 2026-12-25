"""Explicitly supported image/group metrics and whole-group paired uncertainty."""

from __future__ import annotations

import numpy as np
import pandas as pd


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def group_weights(groups):
    groups = pd.Series(list(groups))
    if groups.isna().any():
        raise ValueError('Every row requires a known evaluation group')
    return (1.0 / groups.map(groups.value_counts())).to_numpy()


def metrics(rows: pd.DataFrame, classes: list[str], *, weighting='image', prediction='reported_label', include_curve=True):
    """Unknown expected labels are negatives. Rejections remain errors in predictive metrics."""
    if weighting not in ('image', 'equal_group'):
        raise ValueError('Unknown weighting')
    w = group_weights(rows.group_id) if weighting == 'equal_group' else np.ones(len(rows))
    true = rows.expected_label.fillna('__negative__').to_numpy()
    pred = rows[prediction].fillna('__abstain__').to_numpy()
    supported = np.isin(true, classes)
    reported = np.isin(pred, classes)
    true = np.where(supported, true, '__negative__')
    pred = np.where(reported, pred, '__abstain__')
    correct = true == pred
    per_class = {}
    for c in classes:
        positive, called = true == c, pred == c
        tp, fp = w[positive & called].sum(), w[~positive & called].sum()
        fn, tn = w[positive & ~called].sum(), w[~positive & ~called].sum()
        precision, recall = ratio(tp, tp + fp), ratio(tp, tp + fn)
        candidate_column = 'threshold_accepted_labels' if 'threshold_accepted_labels' in rows else 'accepted_labels'
        candidate = (rows[candidate_column].map(lambda labels, label=c: label in labels).to_numpy(dtype=bool)
                     if prediction == 'reported_label' and 'accepted_labels' in rows else called)
        per_class[c] = {
            'precision': precision, 'recall': recall, 'fpr': ratio(fp, fp + tn),
            'f1': ratio(2 * tp, 2 * tp + fp + fn) if tp + fn else None,
            'coverage': ratio(w[positive & reported].sum(), w[positive].sum()),
            'candidate_set_fpr': ratio(w[~positive & candidate].sum(), w[~positive].sum()),
            'positive_images': int(positive.sum()),
            'positive_groups': int(rows.loc[positive, 'group_id'].nunique()),
            'accepted_groups': int(rows.loc[called, 'group_id'].nunique()),
        }
    def macro(field):
        values = [v[field] for v in per_class.values()]
        return float(np.mean(values)) if values and all(v is not None for v in values) else None
    actual_axis = classes + ['__negative__']
    predicted_axis = classes + ['__abstain__']
    matrix = [[float(w[(true == a) & (pred == b)].sum()) for b in predicted_axis] for a in actual_axis]
    curve = []
    if include_curve and 'confidence' in rows:
        score_column = {'head_label': 'head_scores', 'legacy_match_label': 'class_scores'}.get(prediction)
        if score_column in rows:
            conf = rows[score_column].map(lambda value: max(value.values()) if isinstance(value, dict) and value else np.nan).to_numpy(float)
        else:
            conf = rows.confidence.to_numpy(float)
        for threshold in sorted(set(conf[np.isfinite(conf)]), reverse=True):
            take = reported & (conf >= threshold)
            acc = ratio(w[take & correct].sum(), w[take].sum())
            curve.append({'threshold': float(threshold), 'coverage': ratio(w[take].sum(), w.sum()),
                          'risk': None if acc is None else 1 - acc})
    return {
        'images': len(rows), 'groups': int(rows.group_id.nunique()), 'weighting': weighting,
        'macro_f1': macro('f1'), 'balanced_accuracy': macro('recall'),
        'accuracy': ratio(w[supported & correct].sum(), w[supported].sum()),
        'coverage': ratio(w[reported].sum(), w.sum()),
        'supported_condition_coverage': ratio(w[reported & supported].sum(), w[supported].sum()),
        'selective_accuracy': ratio(w[reported & correct].sum(), w[reported].sum()),
        'any_condition_false_report_rate': ratio(w[reported & ~supported].sum(), w[~supported].sum()),
        'per_class': per_class,
        'confusion_matrix': {'true_labels': actual_axis, 'predicted_labels': predicted_axis, 'values': matrix},
        'risk_coverage': curve,
    }


def paired_group_bootstrap(left, right, statistic, *, replicates=2000, seed=42):
    """Return a paired right-minus-left interval. Undefined replicates invalidate the interval.

    Each group draw gets a new ID so repeated draws retain their multiplicity under
    equal-group weighting. Pairing is by image ID, never incidental row order.
    """
    if left.image_id.duplicated().any() or right.image_id.duplicated().any():
        raise ValueError('Bootstrap requires unique image IDs within an experiment')
    a = left.sort_values('image_id').reset_index(drop=True)
    b = right.sort_values('image_id').reset_index(drop=True)
    if not a[['image_id', 'group_id', 'expected_label']].equals(b[['image_id', 'group_id', 'expected_label']]):
        raise ValueError('Paired rows must have identical IDs, grouping and expected labels')
    groups = sorted(a.group_id.unique())
    if not groups or replicates < 1:
        raise ValueError('Nonempty groups and positive replicate count required')
    indices = {g: np.flatnonzero(a.group_id.to_numpy() == g) for g in groups}
    rng, values = np.random.default_rng(seed), []
    for _ in range(replicates):
        draws = rng.choice(groups, len(groups), replace=True)
        ix = np.concatenate([indices[g] for g in draws])
        ids = np.concatenate([np.full(len(indices[g]), j) for j, g in enumerate(draws)])
        aa, bb = a.iloc[ix].copy(), b.iloc[ix].copy()
        aa['group_id'], bb['group_id'] = ids, ids
        x, y = statistic(aa), statistic(bb)
        values.append(None if x is None or y is None else y - x)
    valid = [v for v in values if v is not None and np.isfinite(v)]
    return {'replicates': replicates, 'defined_replicates': len(valid), 'seed': seed,
            'lower': float(np.quantile(valid, .025)) if len(valid) == replicates else None,
            'upper': float(np.quantile(valid, .975)) if len(valid) == replicates else None,
            'reason': None if len(valid) == replicates else 'unsupported_metric_in_resampled_groups'}


def bootstrap_intervals(rows, classes, *, weighting='image', prediction='reported_label', replicates=2000, seed=42):
    """Percentile intervals for rates and per-class metrics, preserving entire groups."""
    # Compress to group confusion counts: multiplying a group's matrix by its draw
    # multiplicity is exactly equivalent to copying all its images in each draw.
    groups = sorted(rows.group_id.unique())
    matrices = []
    for group in groups:
        part = rows[rows.group_id == group]
        summary = metrics(part, classes, weighting=weighting, prediction=prediction, include_curve=False)
        matrices.append(summary['confusion_matrix']['values'])
    matrices = np.asarray(matrices, dtype=float)
    if not groups:
        raise ValueError('Nonempty groups required')
    def values(matrix):
        tp = np.diag(matrix)[:len(classes)]
        support, accepted = matrix[:len(classes)].sum(1), matrix[:, :len(classes)].sum(0)
        fp = accepted - tp
        with np.errstate(divide='ignore', invalid='ignore'):
            precision, recall = tp / accepted, tp / support
            fpr = fp / (matrix.sum() - support)
            f1 = 2 * tp / (support + accepted)
            f1[support == 0] = np.nan
            result = {'macro_f1': np.mean(f1), 'balanced_accuracy': np.mean(recall),
                      'coverage': accepted.sum() / matrix.sum(),
                      'selective_accuracy': tp.sum() / accepted.sum(),
                      'any_condition_false_report_rate': matrix[-1, :-1].sum() / matrix[-1].sum()}
        for i, c in enumerate(classes):
            for name, array in [('precision', precision), ('recall', recall), ('fpr', fpr)]:
                result[f'{c}.{name}'] = array[i]
        return result
    samples = {}
    rng = np.random.default_rng(seed)
    for _ in range(replicates):
        draw = rng.integers(0, len(groups), len(groups))
        for name, value in values(matrices[draw].sum(0)).items():
            samples.setdefault(name, []).append(value)
    out = {}
    for name, sample in samples.items():
        valid = np.asarray(sample)[np.isfinite(sample)]
        out[name] = {'lower': float(np.quantile(valid, .025)) if len(valid) == replicates else None,
                     'upper': float(np.quantile(valid, .975)) if len(valid) == replicates else None,
                     'defined_replicates': len(valid), 'replicates': replicates, 'seed': seed}
    return out
