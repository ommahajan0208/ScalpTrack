"""TRAIN-only legacy reference construction, separate from policy development."""

from __future__ import annotations

import numpy as np
import pandas as pd

from scalptrack.deep import MatchScorer, normalise
from scalptrack.reliability_metrics import metrics
from scalptrack.reliability_protocol import checked_folds
from scalptrack.reliability_training import Recipe, feature_matrix, fit_head


class EmbeddingHead:
    """Adapt the Phase 4 group-column estimator to MatchScorer's embedding input."""

    def __init__(self, estimator):
        self.estimator = estimator
        self.classes_ = estimator.classes_

    def predict_proba(self, embeddings):
        return self.estimator.predict_proba(np.column_stack([normalise(embeddings), np.zeros(len(embeddings))]))


def fit_reference_scorer(embeddings, rows, recipe, *, seed=17, weights=(0., 10., 20.)):
    """Select similarity weight on grouped TRAIN CV; reserve a TRAIN reference fold.

    Every CV held fold is disjoint from its head and empirical CDF groups.
    Final reference fold is excluded from weight selection and final head fitting.
    The result is a research scorer, never a replacement active bundle.
    """
    if set(rows.split_v2) != {'train'} or rows.image_id.duplicated().any():
        raise ValueError('Only unique frozen TRAIN records may fit reference scores')
    if len(rows) != len(embeddings) or not weights or not np.isfinite(weights).all():
        raise ValueError('Aligned embeddings and finite preregistered weights required')
    if recipe['head'] != 'logistic_regression':
        raise ValueError('Legacy probability recipe requires a logistic regression head')
    rows = rows.reset_index(drop=True)
    embeddings = np.asarray(embeddings)
    assignments, _ = checked_folds(rows, 3, seed)
    reference = np.flatnonzero(assignments == 0)
    fitting = np.flatnonzero(assignments != 0)
    cv_rows = rows.iloc[fitting].reset_index(drop=True)
    cv_emb = embeddings[fitting]
    folds, count = checked_folds(cv_rows, 3, seed)
    recipe = Recipe(**recipe)
    classes = sorted(rows.canonical_label.unique())
    trace, scores = [], []

    def build(fit_ids, ref_ids, data_rows, data_emb, weight):
        if set(data_rows.iloc[fit_ids].group_id) & set(data_rows.iloc[ref_ids].group_id):
            raise ValueError('Reference/head group leakage')
        head = fit_head(recipe, feature_matrix(data_emb[fit_ids], data_rows.iloc[fit_ids].group_id),
                        data_rows.iloc[fit_ids], seed)
        scorer = MatchScorer(EmbeddingHead(head), data_emb[fit_ids],
                             data_rows.iloc[fit_ids].canonical_label.to_numpy(), weight=weight)
        scorer.calibrate(data_emb[ref_ids], data_rows.iloc[ref_ids].canonical_label.to_numpy())
        return scorer

    for weight in weights:
        predictions = []
        for fold in range(count):
            held = np.flatnonzero(folds == fold)
            ref = np.flatnonzero(folds == (fold + 1) % count)
            fit = np.flatnonzero((folds != fold) & (folds != (fold + 1) % count))
            scorer = build(fit, ref, cv_rows, cv_emb, weight)
            probabilities = scorer(cv_emb[held])
            labels = np.asarray(scorer.match_classes)[probabilities.argmax(axis=1)]
            part = cv_rows.iloc[held][['image_id', 'group_id', 'canonical_label']].rename(columns={'canonical_label': 'expected_label'})
            part['reported_label'] = labels
            predictions.append(part)
            trace.extend({'weight': float(weight), 'fold': fold, 'image_id': row.image_id,
                          'group_id': row.group_id, 'role': role}
                         for ids, role in ((fit, 'head_fit'), (ref, 'reference_cdf'), (held, 'weight_selection'))
                         for row in cv_rows.iloc[ids].itertuples())
        summary = metrics(pd.concat(predictions), classes, weighting='equal_group', include_curve=False)
        scores.append({'weight': float(weight), 'macro_f1': summary['macro_f1']})
    best = max(scores, key=lambda r: (r['macro_f1'], -r['weight']))
    scorer = build(fitting, reference, rows, embeddings, best['weight'])
    trace.extend({'weight': best['weight'], 'fold': 'final', 'image_id': row.image_id,
                  'group_id': row.group_id, 'role': role}
                 for ids, role in ((fitting, 'head_fit'), (reference, 'reference_cdf'))
                 for row in rows.iloc[ids].itertuples())
    return scorer, {'weight_selection': scores, 'selected_weight': best['weight'], 'allocations': trace,
                    'reference_role': 'train_only_disjoint_from_head_and_policy_development',
                    'fit_groups': sorted(set(rows.group_id)), 'recipe': recipe.__dict__}
