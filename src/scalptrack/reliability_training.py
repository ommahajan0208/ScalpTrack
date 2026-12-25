"""Bounded TRAIN-only head experiments. Artifacts here are research candidates, not runtime bundles.

The final column of fitting matrices carries a numeric connected-group code. Estimators
remove it before scaling/prediction; this lets sklearn's explicit calibration folds
slice group membership alongside features without relying on metadata routing.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from scalptrack.deep import LETTERBOX_VERSION, PREPROCESSING_VERSION, normalise
from scalptrack.reliability_metrics import group_weights, metrics, paired_group_bootstrap
from scalptrack.reliability_protocol import checked_folds, load_frozen

WEIGHTING = ('existing_image_class_balanced', 'equal_group', 'equal_class_equal_group')


@dataclass(frozen=True)
class Recipe:
    head: str
    C: float
    weighting: str

    @property
    def experiment_id(self):
        return f'{self.head}_C{self.C:g}_{self.weighting}'


def candidate_recipes(protocol):
    grid = protocol['candidates']
    return [Recipe(head, float(c), weighting)
            for head, key in [('logistic_regression', 'logistic_regression_C'), ('linear_svc', 'linear_svc_C')]
            for c in grid[key] for weighting in grid['weighting']]


def fitting_weights(y, groups, mode):
    """Return explicit scaler/head weights, recomputed within each estimator-fit subset."""
    y, groups = np.asarray(y), np.asarray(groups)
    if mode not in WEIGHTING:
        raise ValueError('Unknown weighting recipe')
    if pd.isna(groups).any():
        raise ValueError('Missing fitting groups')
    scaler = np.ones(len(y))
    if mode == 'existing_image_class_balanced':
        counts = pd.Series(y).value_counts()
        head = np.array([1 / counts[c] for c in y])
    else:
        head = group_weights(groups)
        if mode == 'equal_class_equal_group':
            # Mixed-label connected groups retain their full size in the denominator.
            counts = pd.DataFrame({'label': y, 'group': groups}).drop_duplicates().groupby('label').size()
            head = head / np.array([counts[c] for c in y])
        scaler = head / head.mean()
    return scaler, head / head.mean()


class GroupWeightedHead(ClassifierMixin, BaseEstimator):
    """Cloneable head that applies the declared weights to both supported fitting steps."""

    def __init__(self, head='logistic_regression', C=.03, weighting='existing_image_class_balanced', seed=17):
        self.head, self.C, self.weighting, self.seed = head, C, weighting, seed

    def fit(self, X, y, sample_weight=None):
        # CalibratedClassifierCV's sample_weight is used for sigmoid fitting. Head and
        # scaler weights follow the recipe and are recalculated on this fit's groups.
        sw, hw = fitting_weights(y, X[:, -1], self.weighting)
        self.scaler_ = StandardScaler().fit(X[:, :-1], sample_weight=sw)
        if self.head == 'logistic_regression':
            self.head_ = LogisticRegression(C=self.C, max_iter=3000, random_state=self.seed)
        elif self.head == 'linear_svc':
            self.head_ = LinearSVC(C=self.C, dual='auto', max_iter=10000, random_state=self.seed)
        else:
            raise ValueError('Unknown head family')
        self.head_.fit(self.scaler_.transform(X[:, :-1]), y, sample_weight=hw)
        self.classes_ = self.head_.classes_
        self.n_features_in_ = X.shape[1]
        return self

    def decision_function(self, X):
        return self.head_.decision_function(self.scaler_.transform(X[:, :-1]))

    def predict(self, X):
        return self.head_.predict(self.scaler_.transform(X[:, :-1]))

    def predict_proba(self, X):
        if self.head != 'logistic_regression':
            raise ValueError('Uncalibrated SVC has decision scores, not probabilities')
        return self.head_.predict_proba(self.scaler_.transform(X[:, :-1]))


def feature_matrix(embeddings, groups):
    embeddings = np.asarray(embeddings)
    if embeddings.ndim != 2 or not np.isfinite(embeddings).all() or len(embeddings) != len(groups):
        raise ValueError('Finite aligned embedding matrix required')
    codes = pd.factorize(groups, sort=True)[0]
    if (codes < 0).any():
        raise ValueError('Missing fitting groups')
    return np.column_stack([normalise(embeddings), codes])


def explicit_splits(rows, seed, requested=3):
    assignments, count = checked_folds(rows, requested, seed)
    return [(np.flatnonzero(assignments != f), np.flatnonzero(assignments == f)) for f in range(count)]


def fit_head(recipe, X, rows, seed, *, calibrated=False, fold_sink=None):
    estimator = GroupWeightedHead(**asdict(recipe), seed=int(seed))
    if calibrated:
        splits = explicit_splits(rows, seed)
        if fold_sink is not None:
            for fold, (fit, held) in enumerate(splits):
                fold_sink.extend({'calibration_fold': fold, 'image_id': row.image_id,
                                  'group_id': row.group_id, 'role': role}
                                 for indices, role in [(fit, 'estimator_fit'), (held, 'sigmoid_fit')]
                                 for row in rows.iloc[indices].itertuples())
        estimator = CalibratedClassifierCV(estimator, method='sigmoid', cv=splits, ensemble=True, n_jobs=1)
        estimator.fit(X, rows.canonical_label.to_numpy(), sample_weight=group_weights(rows.group_id))
    else:
        estimator.fit(X, rows.canonical_label.to_numpy())
    return estimator


def prediction_rows(model, X, rows, **fields):
    predicted = model.predict(X)  # warm before latency measurement
    started = time.perf_counter()
    model.predict(X)
    latency = (time.perf_counter() - started) / len(rows)
    scores = model.decision_function(X) if not isinstance(model, CalibratedClassifierCV) else None
    probabilities = None
    if isinstance(model, CalibratedClassifierCV) or model.head == 'logistic_regression':
        probabilities = model.predict_proba(X)
    result = rows[['image_id', 'group_id', 'canonical_label']].rename(columns={'canonical_label': 'expected_label'}).copy()
    result['reported_label'] = predicted
    result['warm_latency_s'] = latency
    if probabilities is not None:
        result['probabilities'] = list(probabilities.tolist())
    elif scores is not None:
        result['decision_scores'] = list(np.asarray(scores).tolist())
    for key, value in fields.items():
        result[key] = value
    return result


def score_predictions(rows, classes):
    summary = metrics(rows, classes, weighting='equal_group', include_curve=False)
    return {'macro_f1': summary['macro_f1'],
            'worst_class_fpr': max(c['fpr'] for c in summary['per_class'].values()),
            'warm_latency_s': float(rows.warm_latency_s.mean())}


def selection_key(summary):
    return (-summary['macro_f1'], summary['worst_class_fpr'], summary['warm_latency_s'], summary['experiment_id'])


def select_inner(recipes, X, rows, assignments, seed, classes, sink, context):
    summaries = []
    for recipe in recipes:
        parts = []
        for fold in sorted(set(assignments)):
            fit, held = np.flatnonzero(assignments != fold), np.flatnonzero(assignments == fold)
            if set(rows.iloc[fit].group_id) & set(rows.iloc[held].group_id):
                raise ValueError('Inner group leakage')
            model = fit_head(recipe, X[fit], rows.iloc[fit], seed)
            part = prediction_rows(model, X[held], rows.iloc[held], experiment_id=recipe.experiment_id,
                                   inner_fold=int(fold), seed=int(seed), **context)
            sink(part)
            parts.append(part)
        # Select by mean across held folds, rather than pooling unequal fold support.
        per_fold = [score_predictions(part, classes) for part in parts]
        summaries.append({'experiment_id': recipe.experiment_id,
                          **{key: float(np.mean([s[key] for s in per_fold])) for key in per_fold[0]}})
    best = min(summaries, key=selection_key)
    return next(r for r in recipes if r.experiment_id == best['experiment_id']), summaries


def probability_metrics(rows, classes, bins=10):
    """Group-weighted proper scores and fixed-bin one-vs-rest reliability data."""
    p = np.stack(rows.probabilities)
    y = rows.expected_label.to_numpy()
    w = group_weights(rows.group_id)
    indicator = (y[:, None] == np.asarray(classes)[None, :]).astype(float)
    curves = {}
    for j, label in enumerate(classes):
        records = []
        for i in range(bins):
            take = (p[:, j] >= i / bins) & ((p[:, j] < (i + 1) / bins) if i < bins - 1 else (p[:, j] <= 1))
            mass = w[take].sum()
            records.append({'lower': i / bins, 'upper': (i + 1) / bins, 'images': int(take.sum()),
                            'groups': int(rows.loc[take, 'group_id'].nunique()),
                            'mean_probability': float(np.average(p[take, j], weights=w[take])) if mass else None,
                            'observed_fraction': float(np.average(indicator[take, j], weights=w[take])) if mass else None})
        curves[label] = records
    return {'log_loss': float(log_loss(y, p, labels=classes, sample_weight=w)),
            'multiclass_brier': float(np.average(np.sum((p - indicator) ** 2, axis=1), weights=w)),
            'reliability': curves, 'weighting': 'equal_group', 'brier_definition': 'sum_over_classes'}


def validate_inputs(frozen, embeddings):
    identity, protocol = load_frozen(frozen)
    memberships = pd.read_csv(frozen / 'memberships.csv')
    rows = memberships[memberships.split_v2 == 'train'].sort_values('image_id').reset_index(drop=True)
    folds = pd.read_csv(frozen / 'folds.csv')
    required = {PREPROCESSING_VERSION, LETTERBOX_VERSION}
    if set(embeddings) != required:
        raise ValueError('Both independently computed geometries are required')
    matrices = {}
    for geometry, (ids, values) in embeddings.items():
        if len(set(ids)) != len(ids) or set(ids) != set(rows.image_id):
            raise ValueError('Embeddings must cover exactly frozen TRAIN IDs, once each')
        lookup = dict(zip(ids, values))
        matrices[geometry] = feature_matrix(np.stack([lookup[i] for i in rows.image_id]), rows.group_id)
    if set(folds.seed) != set(protocol['seeds']):
        raise ValueError('Missing frozen seeds')
    for seed in protocol['seeds']:
        seed_rows = folds[folds.seed == seed]
        held = seed_rows[seed_rows.role == 'outer_evaluation']
        if held.image_id.duplicated().any() or set(held.image_id) != set(rows.image_id):
            raise ValueError('Outer evaluation must cover TRAIN exactly once')
        for _, part in seed_rows.groupby('outer_fold'):
            aligned = part.set_index('image_id').reindex(rows.image_id)
            if part.image_id.duplicated().any() or set(part.image_id) != set(rows.image_id) or aligned.group_id.isna().any():
                raise ValueError('Incomplete frozen fold')
            if not np.array_equal(aligned.group_id, rows.group_id) or not np.array_equal(aligned.canonical_label, rows.canonical_label):
                raise ValueError('Frozen fold identity/labels differ from membership')
            if not set(aligned.role) <= {'outer_fit', 'outer_evaluation'}:
                raise ValueError('Unknown fold role')
            if (aligned.groupby('group_id').role.nunique() != 1).any():
                raise ValueError('Outer group leakage')
            fitting = aligned[aligned.role == 'outer_fit']
            if fitting.inner_fold.isna().any() or (fitting.groupby('group_id').inner_fold.nunique() != 1).any():
                raise ValueError('Inner group leakage or missing assignments')
            classes = set(rows.canonical_label)
            for _, inner in fitting.groupby('inner_fold'):
                if set(inner.canonical_label) != classes or set(fitting.drop(inner.index).canonical_label) != classes:
                    raise ValueError('Unsupported inner fold')
            if set(aligned[aligned.role == 'outer_evaluation'].canonical_label) != classes:
                raise ValueError('Unsupported outer fold')
    return identity, protocol, rows, folds, matrices


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def save_reliability_diagrams(report, destination, classes):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    for result in report['per_seed']:
        columns = min(3, len(classes))
        fig, axes = plt.subplots(int(np.ceil(len(classes) / columns)), columns, squeeze=False,
                                 figsize=(4 * columns, 3.4 * int(np.ceil(len(classes) / columns))))
        for ax, label in zip(axes.flat, classes):
            ax.plot([0, 1], [0, 1], ':', color='grey')
            for name in ('uncalibrated', 'calibrated'):
                if 'reliability' not in result[name]:
                    continue
                curve = [b for b in result[name]['reliability'][label] if b['mean_probability'] is not None]
                ax.plot([b['mean_probability'] for b in curve], [b['observed_fraction'] for b in curve], 'o-', label=name)
            ax.set(title=label, xlim=(0, 1), ylim=(0, 1), xlabel='Model score', ylabel='Observed folder-label fraction')
            ax.legend()
        for ax in list(axes.flat)[len(classes):]:
            ax.set_visible(False)
        fig.suptitle(f"TRAIN-only held-group reliability; seed {result['seed']}")
        fig.tight_layout()
        fig.savefig(destination / f"reliability_seed_{result['seed']}.png", dpi=130)
        plt.close(fig)


def run_experiment(frozen, destination, embeddings, *, provenance=None, roi_probes=None):
    """Run the full predeclared grid, nested geometry selection, calibration and final refit.

    No validation/test features or labels enter this API. All predictions are diagnostic
    head argmax; none are deployed condition reports or disease probabilities.
    """
    identity, protocol, rows, folds, matrices = validate_inputs(frozen, embeddings)
    recipes = candidate_recipes(protocol)
    classes = sorted(rows.canonical_label.unique())
    baseline = Recipe('logistic_regression', .03, 'existing_image_class_balanced')
    if baseline not in recipes:
        raise ValueError('The matched baseline must be included in the frozen grid')
    destination.mkdir(parents=True, exist_ok=False)
    for filename in ('protocol.yaml', 'protocol.json', 'memberships.csv', 'folds.csv'):
        (destination / filename).write_bytes((frozen / filename).read_bytes())
    # Definition exists before the first fit. Active model files are never opened.
    write_json(destination / 'experiment.json', {
        'schema_version': 'reliability-training.v1', 'protocol_digest': identity['protocol_digest'],
        'recipes': [asdict(r) for r in recipes], 'baseline': asdict(baseline),
        'geometries': list(matrices), 'classes': classes, 'provenance': provenance,
        'feature_sha256': {g: hashlib.sha256(x.tobytes()).hexdigest() for g, x in matrices.items()},
        'selection': 'inner mean group macro-F1; worst FPR; warm latency; experiment ID',
        'geometry_selection': 'center-selected head/weighting family; retune C on identical inner folds',
        'calibration': 'three-fold sigmoid ensemble; explicit group splits; equal-group sigmoid weights',
        'scope': 'TRAIN_only_unadjudicated_folder_labels_research_no_promotion',
        'optional_fine_tuning': 'not_run_no_separate_compute_budget',
        'roi_visibility_and_stress': 'held_outer_groups_only' if roi_probes else 'pending_manually_reviewed_development_ROIs',
    })
    outer_records, summaries, selections, calibration_folds, probe_records = [], [], [], [], []
    started = time.perf_counter()
    with (destination / 'inner_predictions.jsonl').open('x', encoding='utf-8') as stream, threadpool_limits(limits=2):
        def sink(part):
            stream.write(part.to_json(orient='records', lines=True))
            stream.flush()

        for seed in protocol['seeds']:
            for outer_fold, part in folds[folds.seed == seed].groupby('outer_fold', sort=True):
                aligned = part.set_index('image_id').reindex(rows.image_id)
                fit = np.flatnonzero(aligned.role.to_numpy() == 'outer_fit')
                held = np.flatnonzero(aligned.role.to_numpy() == 'outer_evaluation')
                training = rows.iloc[fit].reset_index(drop=True)
                assignments = aligned.iloc[fit].inner_fold.to_numpy(int)
                context = {'outer_fold': int(outer_fold), 'stage': 'head', 'geometry': PREPROCESSING_VERSION}
                center = matrices[PREPROCESSING_VERSION]
                winner, scores = select_inner(recipes, center[fit], training, assignments, seed, classes, sink, context)
                summaries.extend({**s, 'seed': int(seed), **context} for s in scores)
                for recipe in recipes:
                    model = fit_head(recipe, center[fit], training, seed)
                    outer_records.append(prediction_rows(model, center[held], rows.iloc[held], seed=int(seed),
                                                        outer_fold=int(outer_fold), geometry=PREPROCESSING_VERSION,
                                                        experiment_id=recipe.experiment_id, stage='all_candidates'))
                # Geometry choices are made INSIDE each outer-training subset. The
                # held-out outer fold never chooses a family, C, geometry or calibrator.
                family = [r for r in recipes if r.head == winner.head and r.weighting == winner.weighting]
                alternatives = []
                for geometry, X in matrices.items():
                    context = {'outer_fold': int(outer_fold), 'stage': 'geometry', 'geometry': geometry}
                    geometry_winner, geometry_scores = select_inner(family, X[fit], training, assignments, seed,
                                                                    classes, sink, context)
                    summaries.extend({**s, 'seed': int(seed), **context} for s in geometry_scores)
                    best_score = next(s for s in geometry_scores if s['experiment_id'] == geometry_winner.experiment_id)
                    alternatives.append((selection_key(best_score) + (geometry,), geometry, geometry_winner))
                _, geometry, recipe = min(alternatives)
                for _, probe_geometry, probe_recipe in alternatives:
                    X = matrices[probe_geometry]
                    for calibrated in (False, True):
                        trace = []
                        model = fit_head(probe_recipe, X[fit], training, seed, calibrated=calibrated, fold_sink=trace)
                        calibration_folds.extend({**r, 'seed': int(seed), 'outer_fold': int(outer_fold),
                                                  'geometry': probe_geometry} for r in trace)
                        predictions = prediction_rows(model, X[held], rows.iloc[held], seed=int(seed),
                                                      outer_fold=int(outer_fold), geometry=probe_geometry,
                                                      experiment_id=probe_recipe.experiment_id,
                                                      stage='geometry_calibrated' if calibrated else 'geometry_uncalibrated')
                        outer_records.append(predictions)
                        if calibrated and roi_probes is not None:
                            probe_records.extend({**r, 'seed': int(seed), 'outer_fold': int(outer_fold)} for r in
                                                 roi_probes(model, rows.iloc[held], probe_geometry))
                            pd.DataFrame(probe_records).to_json(destination / 'roi_probes.jsonl', orient='records', lines=True)
                        if probe_geometry == geometry:
                            nested = predictions.copy()
                            nested['stage'] = 'nested_calibrated' if calibrated else 'nested_uncalibrated'
                            outer_records.append(nested)
                selections.append({'seed': int(seed), 'outer_fold': int(outer_fold), 'geometry': geometry, **asdict(recipe)})
                pd.concat(outer_records, ignore_index=True).to_json(destination / 'outer_predictions.jsonl', orient='records', lines=True)
                write_json(destination / 'inner_scores.json', summaries)
                write_json(destination / 'selections.json', selections)
                pd.DataFrame(calibration_folds).to_csv(destination / 'calibration_folds.csv', index=False)
                print(f'[reliability] seed={seed} outer={outer_fold} complete; {time.perf_counter() - started:.1f}s', flush=True)

        # Final recipe is chosen using TRAIN-only CV across all declared seeds;
        # outer scores do not choose the deployable recipe or calibration method.
        final_scores = []
        for seed in protocol['seeds']:
            assignments, _ = checked_folds(rows, protocol['inner_folds'], seed)
            _, scores = select_inner(recipes, matrices[PREPROCESSING_VERSION], rows, assignments, seed, classes, sink,
                                     {'outer_fold': -1, 'stage': 'final_selection', 'geometry': PREPROCESSING_VERSION})
            final_scores.extend({**s, 'geometry': PREPROCESSING_VERSION, 'seed': int(seed)} for s in scores)
        frame = pd.DataFrame(final_scores)
        mean = frame.groupby(['geometry', 'experiment_id'], as_index=False)[['macro_f1', 'worst_class_fpr', 'warm_latency_s']].mean()
        # Select center family first, then geometry/C inside that head/weighting family.
        center_best = min(mean[mean.geometry == PREPROCESSING_VERSION].to_dict('records'), key=selection_key)
        family_winner = next(r for r in recipes if r.experiment_id == center_best['experiment_id'])
        family = [r for r in recipes if r.head == family_winner.head and r.weighting == family_winner.weighting]
        allowed = {r.experiment_id for r in family}
        for seed in protocol['seeds']:
            assignments, _ = checked_folds(rows, protocol['inner_folds'], seed)
            _, scores = select_inner(family, matrices[LETTERBOX_VERSION], rows, assignments, seed, classes, sink,
                                     {'outer_fold': -1, 'stage': 'final_selection', 'geometry': LETTERBOX_VERSION})
            final_scores.extend({**s, 'geometry': LETTERBOX_VERSION, 'seed': int(seed)} for s in scores)
        mean = pd.DataFrame(final_scores).groupby(['geometry', 'experiment_id'], as_index=False)[['macro_f1', 'worst_class_fpr', 'warm_latency_s']].mean()
        final = min(mean[mean.experiment_id.isin(allowed)].to_dict('records'), key=lambda r: selection_key(r) + (r['geometry'],))
        final_recipe = next(r for r in recipes if r.experiment_id == final['experiment_id'])
        final_trace = []
        model = fit_head(final_recipe, matrices[final['geometry']], rows, protocol['seeds'][0],
                         calibrated=True, fold_sink=final_trace)
        pd.DataFrame(final_trace).to_csv(destination / 'final_calibration_folds.csv', index=False)
        write_json(destination / 'final_selection_scores.json', final_scores)
        # A separate artifact contract intentionally cannot be consumed as a v3/v4 bundle.
        candidate = {'artifact_type': 'research_calibrated_head.v1', 'estimator': model,
                     'preprocessing_version': final['geometry'], 'recipe': asdict(final_recipe),
                     'classes': classes, 'protocol_digest': identity['protocol_digest'],
                     'policy': None, 'promoted': False, 'fit_scope': 'train_only', 'provenance': provenance,
                     'training_features_sha256': hashlib.sha256(matrices[final['geometry']].tobytes()).hexdigest()}
        from scalptrack.model_release import digest
        candidate['fit_membership_digest'] = digest(rows[['image_id', 'group_id']].sort_values('image_id').to_dict('records'))
        candidate['calibration_membership_digest'] = digest(pd.DataFrame(final_trace)[
            ['calibration_fold', 'image_id', 'group_id', 'role']].sort_values(['calibration_fold', 'image_id']).to_dict('records'))
        joblib.dump(candidate, destination / 'candidate.joblib')
        loaded = joblib.load(destination / 'candidate.joblib')
        np.testing.assert_allclose(model.predict_proba(matrices[final['geometry']][:8]),
                                   loaded['estimator'].predict_proba(matrices[final['geometry']][:8]))

    predictions = pd.concat(outer_records, ignore_index=True)
    report = experiment_report(predictions, classes, baseline.experiment_id, protocol)
    report.update(final_recipe=asdict(final_recipe), preprocessing_version=final['geometry'],
                  elapsed_s=time.perf_counter() - started, promoted=False,
                  candidate_sha256=hashlib.sha256((destination / 'candidate.joblib').read_bytes()).hexdigest(),
                  optional_fine_tuning='not_run_no_separate_compute_budget',
                  manual_roi_evaluation='held_group_probes_completed' if roi_probes else 'pending_qualified_annotations',
                  qualified_label_review='pending_phase3_dependency',
                  status='research_only_no_independent_claim')
    write_json(destination / 'report.json', report)
    save_reliability_diagrams(report, destination, classes)
    if probe_records:
        probes = pd.DataFrame(probe_records)
        summaries = []
        for (seed, geometry, probe), part in probes.groupby(['seed', 'geometry', 'probe']):
            weights = group_weights(part.group_id)
            summaries.append({'seed': int(seed), 'geometry': geometry, 'probe': probe,
                              'images': len(part), 'groups': part.group_id.nunique(),
                              'roi_label_agreement': float(np.average(part.agrees_with_roi, weights=weights)),
                              'accuracy': float(np.average(part.reported_label == part.expected_label, weights=weights)),
                              'mean_lesion_rectangle_fraction_retained': float(np.average(part.lesion_rectangle_fraction_retained, weights=weights))})
        write_json(destination / 'roi_probe_summary.json', summaries)
    return report


def experiment_report(predictions, classes, baseline_id, protocol):
    per_seed, paired = [], []
    for seed, seed_rows in predictions.groupby('seed'):
        baseline = seed_rows[(seed_rows.stage == 'all_candidates') & (seed_rows.experiment_id == baseline_id)].copy()
        candidate = seed_rows[seed_rows.stage == 'nested_calibrated'].copy()
        stat = lambda r: metrics(r, classes, weighting='equal_group', include_curve=False)['macro_f1']
        base_score, candidate_score = stat(baseline), stat(candidate)
        interval = paired_group_bootstrap(baseline, candidate, stat, replicates=protocol['bootstrap']['replicates'],
                                         seed=protocol['bootstrap']['seed'])
        probability = probability_metrics(candidate, classes)
        uncalibrated = seed_rows[seed_rows.stage == 'nested_uncalibrated']
        raw_probability = (probability_metrics(uncalibrated, classes)
                           if 'probabilities' in uncalibrated and uncalibrated.probabilities.map(lambda x: isinstance(x, list)).all()
                           else {'reason': 'Uncalibrated SVC decision scores have no probability semantics'})
        per_seed.append({'seed': int(seed), 'baseline_macro_f1': base_score, 'candidate_macro_f1': candidate_score,
                         'difference': candidate_score - base_score, 'paired_interval': interval,
                         'calibrated': probability, 'uncalibrated': raw_probability})
        paired.append(interval)
    gain = float(np.mean([r['difference'] for r in per_seed]))
    target = protocol['targets']['GATE-003']
    passed = gain >= target['training_cv_macro_f1_gain_min'] and all(i['lower'] is not None and i['lower'] > 0 for i in paired)
    comparisons = []
    comparison_rows = predictions.copy()
    comparison_rows['comparison'] = np.where(comparison_rows.stage == 'all_candidates',
                                              comparison_rows.experiment_id, 'inner_selected_recipe')
    # Nested geometry may change between outer folds; pool that procedure across
    # geometries for its overall OOF metric, retaining separate geometry probes.
    comparison_rows['comparison_geometry'] = np.where(comparison_rows.stage.str.startswith('nested_'),
                                                       'inner_selected_geometry', comparison_rows.geometry)
    for (seed, stage, geometry, experiment_id), part in comparison_rows.groupby(['seed', 'stage', 'comparison_geometry', 'comparison']):
        # Per-candidate outer metrics are exploratory, never hyperparameter inputs.
        comparisons.append({'seed': int(seed), 'stage': stage, 'geometry': geometry,
                            'experiment_id': experiment_id, **score_predictions(part, classes),
                            'metrics': {weighting: metrics(part, classes, weighting=weighting, include_curve=False)
                                        for weighting in ('image', 'equal_group')}})
    geometry_probability = []
    for (seed, geometry), part in predictions[predictions.stage == 'geometry_calibrated'].groupby(['seed', 'geometry']):
        geometry_probability.append({'seed': int(seed), 'geometry': geometry, **probability_metrics(part, classes)})
    return {'per_seed': per_seed, 'outer_comparisons': comparisons,
            'geometry_calibration': geometry_probability, 'mean_macro_f1_gain': gain,
            'GATE-003': {'passed': passed, 'criterion': 'mean gain >=0.03 and positive paired interval in every seed',
                         'outcome': 'training_only_improvement' if passed else 'inconclusive_retain_frozen_baseline'},
            'limitations': ['Unadjudicated folder labels; copy groups are not verified patients.',
                           'Geometry/weighting/calibration evaluation uses TRAIN only; no independent claim.',
                           'Validation is reserved for policy development; historical test was not read.',
                           'No reporting thresholds, OOD support, ROI support or promotion are established.']}
