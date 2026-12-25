"""Pure reporting decisions; score production and historical comparison are separate."""

import math

POLICY_VERSION = 'singleton_abstention_v1'


def legacy_policy(thresholds, ood_threshold):
    """Explicit research compatibility adapter; these thresholds are not newly validated."""
    return {'version': POLICY_VERSION, 'score_type': 'legacy_match_percentile',
            'provenance': 'v3_legacy_thresholds_research_only',
            'classes': {c: {'enabled': True, 'threshold': float(t)} for c, t in thresholds.items()},
            'domains': {'full_image': {'supported': True, 'ood_threshold': float(ood_threshold)},
                        'roi': {'supported': False, 'reason': 'ROI policy development support unavailable'}},
            'research_only': True, 'healthy_reporting': False}


def decide(scores, ood_result, eligibility, policy):
    """Eligibility -> OOD -> class thresholds -> singleton/ambiguity, without mutation.

    Disabled classes use a null threshold. Missing/invalid score or similarity data
    fail closed. Ranked labels are research diagnostics, never a public prediction.
    """
    output = {'verdict': 'unavailable', 'predicted_label': None, 'reported_label': None,
              'accepted_labels': [], 'multiple_accepted': False, 'top_score': None,
              'threshold_accepted_labels': [],
              'condition_threshold': None, 'rejection_reason': None,
              'research_ranked_labels': [], 'research_nearest_label': None,
              'policy_version': policy['version'], 'decision_trace': []}

    def reject(reason):
        output['rejection_reason'] = reason
        output['decision_trace'].append(reason)
        return output

    domain = policy.get('domains', {}).get(eligibility.get('domain', 'full_image'), {})
    if not eligibility.get('eligible', False):
        return reject(eligibility.get('reason', 'input_ineligible'))
    if not domain.get('supported', False):
        return reject(domain.get('reason', 'unsupported_input_domain'))
    classes = policy['classes']
    if (not scores or set(scores) != set(classes)
            or any(not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 <= v <= 1 for v in scores.values())):
        return reject('invalid_scores')
    for spec in classes.values():
        threshold = spec.get('threshold')
        if spec['enabled'] and (threshold is None or not math.isfinite(threshold) or not 0 <= threshold <= 1):
            return reject('invalid_class_threshold')
    ranked = sorted(scores, key=lambda c: (-scores[c], c))
    output.update(research_ranked_labels=ranked, research_nearest_label=ranked[0], top_score=scores[ranked[0]])
    similarity, cutoff = ood_result.get('similarity'), domain.get('ood_threshold')
    if similarity is None or cutoff is None or not math.isfinite(similarity) or not math.isfinite(cutoff):
        return reject('ood_unavailable')
    output['decision_trace'].append('input_eligible')
    output['threshold_accepted_labels'] = sorted(c for c in scores if classes[c]['enabled'] and scores[c] >= classes[c]['threshold'])
    if similarity < cutoff:
        output['verdict'] = 'ood'
        return reject('below_ood_threshold')
    output['decision_trace'].append('ood_passed')
    accepted = sorted(c for c in scores if classes[c]['enabled'] and scores[c] >= classes[c]['threshold'])
    output.update(accepted_labels=accepted, multiple_accepted=len(accepted) > 1)
    output['decision_trace'].append('class_thresholds_applied')
    if not accepted:
        output['verdict'] = 'no_match'
        return reject('no_enabled_class_passed')
    if len(accepted) > 1:
        output['verdict'] = 'ambiguous'
        return reject('multiple_classes_passed')
    label = accepted[0]
    output.update(verdict='match', predicted_label=label, reported_label=label,
                  top_score=scores[label], condition_threshold=classes[label]['threshold'])
    output['decision_trace'].append('singleton_reported')
    return output


def legacy_decision(scores, similarity, p_healthy, *, thresholds, ood_threshold,
                    healthy_threshold=None):
    if not scores or set(scores) != set(thresholds):
        raise ValueError('Scores and per-class thresholds must have identical nonempty classes')
    ranked = dict(sorted(scores.items(), key=lambda item: -item[1]))
    accepted = [label for label, score in ranked.items() if score >= thresholds[label]]
    if similarity < ood_threshold:
        verdict = 'ood'
    elif healthy_threshold is not None and p_healthy >= healthy_threshold:
        verdict = 'healthy'
    elif not accepted:
        verdict = 'no_match'
    else:
        verdict = 'match'
    top = accepted[0] if verdict == 'match' else next(iter(ranked))
    return {'verdict': verdict, 'predicted_label': top,
            'reported_label': top if verdict == 'match' else None,
            'accepted_labels': accepted, 'multiple_accepted': len(accepted) > 1,
            'rejection_reason': None if verdict == 'match' else verdict,
            'top_score': ranked[top], 'condition_threshold': thresholds[top]}
