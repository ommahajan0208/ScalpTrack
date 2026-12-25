import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

from scalptrack.reliability_metrics import metrics, paired_group_bootstrap


def comparison():
    path = Path(__file__).resolve().parents[1] / 'scripts/compare_frozen_geometries.py'
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location('compare_frozen_geometries', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fixtures():
    left = pd.DataFrame([{'image_id': f'{label}{group}{variant}', 'group_id': f'{label}{group}',
                          'expected_label': label, 'reported_label': label if group % 3 else ('b' if label == 'a' else 'a')}
                         for label in ['a', 'b'] for group in range(6) for variant in range(2)])
    right = left.copy()
    right['reported_label'] = right.expected_label
    return left, right


def test_compressed_pairing_matches_explicit_whole_group_resampling():
    mod = comparison()
    left, right = fixtures()
    statistic = lambda rows: metrics(rows, ['a', 'b'], weighting='equal_group', include_curve=False)['macro_f1']
    expected = paired_group_bootstrap(left, right, statistic, replicates=40, seed=17)
    actual = mod.paired_interval(left, right.iloc[::-1], ['a', 'b'], replicates=40, seed=17)
    assert actual['defined_replicates'] == expected['defined_replicates']
    assert actual['lower'] == pytest.approx(expected['lower'])
    assert actual['upper'] == pytest.approx(expected['upper'])


def test_copying_variants_within_a_group_does_not_change_group_weight():
    mod = comparison()
    left, right = fixtures()
    expected = mod.paired_interval(left, right, ['a', 'b'], replicates=40)
    for frame in (left, right):
        copies = frame[frame.group_id.eq('a0')].copy()
        copies['image_id'] += '_copy'
        frame.loc[len(frame):len(frame) + len(copies) - 1] = copies.to_numpy()
    actual = mod.paired_interval(left, right, ['a', 'b'], replicates=40)
    assert actual == expected


def test_pairing_rejects_changed_evaluation_membership():
    mod = comparison()
    left, right = fixtures()
    with pytest.raises(ValueError, match='Paired'):
        mod.paired_interval(left, right.iloc[1:], ['a', 'b'])
