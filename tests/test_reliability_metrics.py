import numpy as np
import pandas as pd
import pytest

from scalptrack.reliability_metrics import bootstrap_intervals, group_weights, metrics, paired_group_bootstrap


def fixture_rows():
    return pd.DataFrame({'image_id': ['a', 'b', 'c', 'd'], 'group_id': ['g1', 'g1', 'g2', 'g3'],
                         'expected_label': ['x', 'x', 'y', None], 'reported_label': ['x', 'x', None, 'x'],
                         'accepted_labels': [['x', 'y'], ['x'], [], ['x']], 'confidence': [.9, .8, .5, .2]})


def test_coverage_selective_accuracy_false_reports_and_undefined_support():
    rows = fixture_rows()
    result = metrics(rows, ['x', 'y'])
    assert result['coverage'] == .75
    assert result['selective_accuracy'] == 2 / 3
    assert result['any_condition_false_report_rate'] == 1
    assert result['per_class']['y']['precision'] is None
    assert result['per_class']['y']['recall'] == 0
    assert result['per_class']['y']['candidate_set_fpr'] == 1 / 3
    assert result['per_class']['y']['fpr'] == 0
    no_negatives = metrics(rows.iloc[:3], ['x', 'y'])
    assert no_negatives['any_condition_false_report_rate'] is None
    assert result['risk_coverage'][0]['risk'] == 0
    rows.loc[3, 'expected_label'] = 'unsupported_condition'
    assert metrics(rows, ['x', 'y'])['confusion_matrix'] == result['confusion_matrix']


def test_group_weight_is_invariant_to_copy_multiplicity():
    rows = fixture_rows().iloc[[0, 2, 3]]
    expanded = pd.concat([rows, rows.iloc[[0]]] * 3, ignore_index=True)
    original = metrics(rows, ['x', 'y'], weighting='equal_group')
    duplicated = metrics(expanded, ['x', 'y'], weighting='equal_group')
    assert duplicated['coverage'] == pytest.approx(original['coverage'])
    assert duplicated['macro_f1'] == pytest.approx(original['macro_f1'])
    assert group_weights(['a', 'a', 'b']).tolist() == [.5, .5, 1]


def test_bootstrap_paired_reproducible_whole_groups_and_undefined():
    rows = fixture_rows()
    observed = []
    def statistic(sample):
        observed.append(sample.groupby('group_id').size().tolist())
        return metrics(sample, ['x', 'y'], include_curve=False)['coverage']
    a = paired_group_bootstrap(rows, rows.iloc[::-1], statistic, replicates=30, seed=17)
    b = paired_group_bootstrap(rows, rows, statistic, replicates=30, seed=17)
    assert a == b
    assert a['lower'] == a['upper'] == 0
    assert all(size in (1, 2) for draw in observed for size in draw)
    undefined = paired_group_bootstrap(rows, rows, lambda sample: None, replicates=5)
    assert undefined['lower'] is None
    assert undefined['defined_replicates'] == 0
    changed = rows.copy()
    changed.loc[0, 'group_id'] = 'other'
    with pytest.raises(ValueError, match='identical'):
        paired_group_bootstrap(rows, changed, statistic)


def test_intervals_preserve_missing_positive_or_accepted_support():
    rows = fixture_rows()
    intervals = bootstrap_intervals(rows, ['x', 'y'], replicates=40)
    assert intervals['y.precision']['lower'] is None
    assert intervals['y.precision']['defined_replicates'] == 0
    assert intervals['macro_f1']['lower'] is None
    assert intervals == bootstrap_intervals(rows, ['x', 'y'], replicates=40)
    assert np.isfinite(intervals['coverage']['lower'])
