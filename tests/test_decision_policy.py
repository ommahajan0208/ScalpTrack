import copy

import pytest

from scalptrack.decision_policy import decide, legacy_decision, legacy_policy


def test_legacy_ood_overrides_and_multiple_matches_are_auditable():
    args = {'thresholds': {'a': .5, 'b': .3}, 'ood_threshold': .7}
    decision = legacy_decision({'a': .9, 'b': .8}, .6, 0, **args)
    assert decision['verdict'] == 'ood'
    assert decision['reported_label'] is None
    assert decision['accepted_labels'] == ['a', 'b']
    decision = legacy_decision({'a': .9, 'b': .8}, .8, 0, **args)
    assert decision['multiple_accepted']
    assert decision['reported_label'] == 'a'  # Historical comparator remains reproducible.
    decision = legacy_decision({'a': .4, 'b': .35}, .8, 0, **args)
    assert decision['reported_label'] == 'b'
    decision = legacy_decision({'a': .1, 'b': .2}, .8, 0, **args)
    assert decision['verdict'] == 'no_match'
    assert decision['reported_label'] is None


@pytest.mark.parametrize('scores,similarity,eligible,domain,verdict,label', [
    ({'a': .9, 'b': .8}, .1, True, 'full_image', 'ood', None),
    ({'a': .9, 'b': .8}, .9, True, 'full_image', 'ambiguous', None),
    ({'a': .1, 'b': .2}, .9, True, 'full_image', 'no_match', None),
    ({'a': .4, 'b': .5}, .9, True, 'full_image', 'match', 'b'),
    ({'a': .9, 'b': .8}, .1, False, 'full_image', 'unavailable', None),
    ({'a': .9, 'b': .8}, .9, True, 'roi', 'unavailable', None),
    ({'a': float('nan'), 'b': .8}, .9, True, 'full_image', 'unavailable', None),
    ({'a': .9, 'b': .8}, None, True, 'full_image', 'unavailable', None),
])
def test_shared_policy_order_and_public_label(scores, similarity, eligible, domain, verdict, label):
    policy = legacy_policy({'a': .5, 'b': .3}, .7)
    before = copy.deepcopy(policy)
    result = decide(scores, {'similarity': similarity}, {'eligible': eligible, 'domain': domain}, policy)
    assert result['verdict'] == verdict
    assert result['predicted_label'] == result['reported_label'] == label
    assert result['decision_trace']
    assert policy == before
    if verdict == 'ambiguous':
        assert result['accepted_labels'] == ['a', 'b']
    if verdict == 'ood':
        assert result['accepted_labels'] == []
        assert result['threshold_accepted_labels'] == ['a', 'b']


def test_disabled_class_cannot_report_and_healthy_never_reported():
    policy = legacy_policy({'a': .5}, .7)
    policy['classes']['a'] = {'enabled': False, 'threshold': None}
    result = decide({'a': 1.}, {'similarity': 1.}, {'eligible': True}, policy)
    assert result['verdict'] == 'no_match'
    assert result['predicted_label'] is None
