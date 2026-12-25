"""Development-only threshold selection with complete curves and explicit support.

No function in this module opens historical test or sealed confirmation data.
Development estimates are selection evidence, not confirmation performance.
"""

from __future__ import annotations

import copy

import numpy as np

from scalptrack.decision_policy import POLICY_VERSION, decide
from scalptrack.reliability_metrics import group_weights, metrics, ratio

SCORE_FAMILIES = ('legacy_match', 'calibrated_head')


def validate_development(rows, classes, excluded_groups=()):
    required = {'image_id', 'group_id', 'expected_label', 'role', 'roi_domain', 'source',
                'negative_kind', 'similarity', 'scores'}
    if not required <= set(rows) or rows.empty:
        raise ValueError(f'Nonempty development records require {sorted(required)}')
    if (rows.image_id.isna().any() or rows.image_id.duplicated().any() or rows.group_id.isna().any()
            or not rows.role.isin(['validation', 'external_development']).all()):
        raise ValueError('Unique development IDs and known groups required; test/confirmation forbidden')
    if set(rows.group_id) & set(excluded_groups):
        raise ValueError('Development groups overlap fitting/calibration/reference groups')
    if not rows.roi_domain.isin(['full_image', 'roi']).all():
        raise ValueError('Unknown ROI domain')
    if rows.source.isna().any() or rows.source.astype(str).str.strip().eq('').any():
        raise ValueError('Source provenance required')
    if not np.isfinite(rows.similarity.to_numpy(float)).all() or not rows.similarity.between(-1, 1).all():
        raise ValueError('Finite cosine similarities required')
    for scores in rows.scores:
        if (not isinstance(scores, dict) or set(scores) != set(classes)
                or not np.isfinite(list(scores.values())).all()
                or any(not 0 <= value <= 1 for value in scores.values())):
            raise ValueError('Complete finite class scores in [0,1] required')


def threshold_curve(rows, label, *, precision_min=.80, fpr_max=.10, groups_min=5):
    """Binary candidate acceptance before OOD/ambiguity; null threshold disables."""
    weights = group_weights(rows.group_id)
    positive = rows.expected_label.eq(label).to_numpy()
    scores = rows.scores.map(lambda value: value[label]).to_numpy(float)
    curve = []
    for threshold in [None, *sorted(set(scores))]:
        take = np.zeros(len(rows), dtype=bool) if threshold is None else scores >= threshold
        tp, fp = weights[take & positive].sum(), weights[take & ~positive].sum()
        precision = ratio(tp, tp + fp)
        recall = ratio(tp, weights[positive].sum())
        fpr = ratio(fp, weights[~positive].sum())
        groups = int(rows.loc[take, 'group_id'].nunique())
        failures = []
        if precision is None or precision < precision_min:
            failures.append('precision_below_target_or_undefined')
        if fpr is None or fpr > fpr_max:
            failures.append('fpr_above_target_or_undefined')
        if recall is None:
            failures.append('no_positive_support')
        if groups < groups_min:
            failures.append('insufficient_accepted_groups')
        curve.append({'threshold': None if threshold is None else float(threshold),
                      'precision': precision, 'recall': recall, 'fpr': fpr,
                      'accepted_groups': groups, 'positive_groups': int(rows.loc[positive, 'group_id'].nunique()),
                      'feasible': threshold is not None and not failures, 'failed_constraints': failures})
    feasible = [point for point in curve if point['feasible']]
    best = max(feasible, key=lambda p: (p['recall'], p['precision'], p['threshold'])) if feasible else None
    return {'enabled': best is not None, 'threshold': best['threshold'] if best else None,
            'selection': best, 'disabled_reason': None if best else 'no_threshold_satisfies_development_constraints',
            'curve': curve}


def apply_policy(rows, policy):
    output = rows.copy()
    decisions = [decide(row.scores, {'similarity': row.similarity},
                        {'eligible': True, 'domain': row.roi_domain}, policy) for row in rows.itertuples()]
    for field in ('verdict', 'reported_label', 'predicted_label', 'accepted_labels', 'rejection_reason',
                  'threshold_accepted_labels', 'decision_trace', 'research_ranked_labels', 'research_nearest_label', 'top_score'):
        output[field] = [decision[field] for decision in decisions]
    output['confidence'] = output.top_score
    return output


def select_ood(rows, policy, domain, *, negative_fpr_max=.10):
    """Retain supported images subject to actual singleton false reports on negatives."""
    part = rows[rows.roi_domain == domain].copy()
    positive = part.expected_label.isin(policy['classes']).to_numpy()
    # Generic historical probes do not qualify as realistic negative sources.
    kinds = set(part.loc[~positive, 'negative_kind'].dropna())
    if part.empty or not positive.any() or not {'healthy', 'non_scalp'} <= kinds:
        return {'supported': False, 'ood_threshold': None, 'curve': [],
                'reason': 'requires_supported_conditions_and_real_healthy_and_non_scalp_negatives'}
    if part.loc[~positive, 'negative_kind'].isna().any():
        raise ValueError('Negative records require source-specific negative_kind')
    weights = group_weights(part.group_id)
    similarities = part.similarity.to_numpy(float)
    # Explicit reject-all sentinel is allowed; zero coverage remains visible and cannot promote.
    thresholds = sorted(set(similarities)) + [float(np.nextafter(max(similarities), np.inf))]
    curve = []
    for threshold in thresholds:
        candidate = copy.deepcopy(policy)
        candidate['domains'][domain] = {'supported': True, 'ood_threshold': threshold}
        predictions = apply_policy(part, candidate)
        reported = predictions.reported_label.notna().to_numpy()
        retained = similarities >= threshold
        fpr = ratio(weights[~positive & reported].sum(), weights[~positive].sum())
        retention = ratio(weights[positive & retained].sum(), weights[positive].sum())
        curve.append({'ood_threshold': float(threshold), 'condition_retention': retention,
                      'negative_false_report_rate': fpr, 'feasible': fpr <= negative_fpr_max,
                      'positive_groups': int(part.loc[positive, 'group_id'].nunique()),
                      'negative_groups': int(part.loc[~positive, 'group_id'].nunique())})
    feasible = [p for p in curve if p['feasible']]
    if not feasible:
        return {'supported': False, 'ood_threshold': None, 'reason': 'ood_constraints_infeasible', 'curve': curve}
    best = max(feasible, key=lambda p: (p['condition_retention'], -p['negative_false_report_rate'], p['ood_threshold']))
    if best['condition_retention'] == 0:
        return {'supported': False, 'ood_threshold': None, 'reason': 'no_supported_conditions_retained',
                'selection': best, 'curve': curve}
    return {'supported': True, 'ood_threshold': best['ood_threshold'], 'selection': best, 'curve': curve,
            'reason': None, 'support_scope': 'development_only_not_independent_confirmation'}


def develop_family(rows, classes, family, *, excluded_groups=()):
    if family not in SCORE_FAMILIES:
        raise ValueError('Only the two preregistered score families are eligible')
    validate_development(rows, classes, excluded_groups)
    policy = {'version': POLICY_VERSION, 'score_type': family, 'research_only': True,
              'healthy_reporting': False, 'classes': {}, 'domains': {},
              'targets': {'precision_min': .80, 'fpr_max': .10, 'accepted_groups_min': 5}}
    # Separate domains prevent unsupported crop records from tuning full-image thresholds.
    domain_policies, reports = {}, {}
    for domain in ('full_image', 'roi'):
        part = rows[rows.roi_domain == domain]
        candidate = copy.deepcopy(policy)
        candidate['classes'] = {c: threshold_curve(part, c) for c in classes}
        candidate['domains'][domain] = select_ood(rows, candidate, domain)
        predictions = apply_policy(part, candidate)
        summary = metrics(predictions, classes, weighting='equal_group', include_curve=False)
        enabled = [c for c in classes if candidate['classes'][c]['enabled']]
        recalls = [summary['per_class'][c]['recall'] for c in enabled]
        reports[domain] = {'metrics': summary, 'enabled_classes': enabled,
                           'eligible_class_macro_recall': float(np.mean(recalls)) if recalls else None,
                           'negative_sources': {str(source): metrics(source_rows, classes, weighting='equal_group', include_curve=False)
                                                for source, source_rows in predictions[~predictions.expected_label.isin(classes)].groupby('source')}}
        domain_policies[domain] = candidate
    # Each domain has independent class thresholds; runtime consumes its selected domain policy.
    return {'family': family, 'domain_policies': domain_policies, 'reports': reports}


def select_family(results):
    """Development recall, selective accuracy, then simpler calibrated head."""
    if set(results) != set(SCORE_FAMILIES):
        raise ValueError('Both preregistered families must be evaluated')

    def key(name):
        eligible = [report for domain, report in results[name]['reports'].items()
                    if results[name]['domain_policies'][domain]['domains'][domain]['supported']]
        recall = [r['eligible_class_macro_recall'] for r in eligible if r['eligible_class_macro_recall'] is not None]
        accuracy = [r['metrics']['selective_accuracy'] for r in eligible if r['metrics']['selective_accuracy'] is not None]
        return (float(np.mean(recall)) if recall else -1,
                float(np.mean(accuracy)) if accuracy else -1, name == 'calibrated_head')

    winner = max(SCORE_FAMILIES, key=key)
    supported = any(policy['domains'][domain]['supported'] and any(c['enabled'] for c in policy['classes'].values())
                    for domain, policy in results[winner]['domain_policies'].items())
    return {'selected_family': winner, 'selection_key': list(key(winner)),
            'status': 'research_only' if supported else 'unsupported', 'promoted': False, 'results': results}
