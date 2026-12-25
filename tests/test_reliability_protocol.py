from pathlib import Path

import pandas as pd
import pytest
import yaml

from scalptrack.reliability_protocol import UnsupportedExperiment, checked_folds, freeze_protocol, load_frozen


def sample_rows(n=7):
    return pd.DataFrame([{'image_id': f'{c}{g}{v}', 'canonical_label': c, 'copy_group_v2': f'{c}{g}',
                          'split_v2': 'train', 'relative_path': f'{c}/{g}/{v}.jpg'}
                         for c in ['a', 'b'] for g in range(n) for v in range(2)])


def test_freeze_nested_group_disjointness_and_membership(tmp_path):
    rows = sample_rows()
    rows.loc[len(rows)] = ['historical', 'a', 'held', 'test', 'held.jpg']
    split = tmp_path / 'split.csv'
    rows.to_csv(split, index=False)
    protocol = Path(__file__).resolve().parents[1] / 'configs/reliability.yaml'
    out = tmp_path / 'frozen'
    freeze_protocol(split, protocol, out)
    identity, config = load_frozen(out)
    assert config['seeds'] == [17, 42, 73]
    assert identity['historical_test'].startswith('already_exposed')
    assert (out / 'original_splits.csv').read_bytes() == split.read_bytes()
    folds = pd.read_csv(out / 'folds.csv')
    assert 'historical' not in set(folds.image_id)
    for _, seed in folds.groupby('seed'):
        held = seed[seed.role == 'outer_evaluation']
        assert set(held.image_id) == set(rows[rows.split_v2 == 'train'].image_id)
        assert not held.image_id.duplicated().any()
        for _, fold in seed.groupby('outer_fold'):
            fitting = fold[fold.role == 'outer_fit']
            evaluation = fold[fold.role == 'outer_evaluation']
            assert not set(fitting.group_id) & set(evaluation.group_id)
            assert (fitting.groupby('group_id').inner_fold.nunique() == 1).all()
            assert fitting.groupby('inner_fold').canonical_label.nunique().eq(2).all()
    (out / 'folds.csv').write_text('corrupted')
    with pytest.raises(ValueError, match='changed'):
        load_frozen(out)


def test_reduce_folds_deterministically_and_reject_small_or_leaked_experiments(tmp_path):
    rows = sample_rows(4).rename(columns={'copy_group_v2': 'group_id'})
    a, count = checked_folds(rows, 5, 17)
    b, _ = checked_folds(rows, 5, 17)
    assert count == 4 and list(a) == list(b)
    with pytest.raises(UnsupportedExperiment):
        checked_folds(rows.iloc[:4], 5, 17)
    rows = sample_rows()
    rows.loc[1, 'split_v2'] = 'test'
    split = tmp_path / 'split.csv'
    rows.to_csv(split, index=False)
    protocol = tmp_path / 'protocol.yaml'
    protocol.write_text(yaml.safe_dump({'seeds': [17], 'outer_folds': 5, 'inner_folds': 3}))
    with pytest.raises(ValueError, match='crosses'):
        freeze_protocol(split, protocol, tmp_path / 'out')
    assert not (tmp_path / 'out').exists()


def test_patient_links_cannot_cross_existing_splits(tmp_path):
    rows = sample_rows()
    rows.loc[2, 'split_v2'] = 'test'
    split = tmp_path / 'split.csv'
    rows.to_csv(split, index=False)
    metadata = rows[['image_id']].copy()
    metadata['patient_id'] = None
    metadata.loc[[0, 2], 'patient_id'] = 'known_patient'
    with pytest.raises(ValueError, match='crosses'):
        freeze_protocol(split, Path('configs/reliability.yaml'), tmp_path / 'out', metadata)


def test_mixed_label_copy_groups_stay_intact_and_every_fold_has_every_class():
    rows = sample_rows(9).rename(columns={'copy_group_v2': 'group_id'})
    rows.loc[rows.group_id == 'b0', 'group_id'] = 'a0'
    folds, count = checked_folds(rows, 5, 42)
    assert count >= 3
    assigned = rows.assign(fold=folds)
    assert assigned.groupby('group_id').fold.nunique().eq(1).all()
    assert assigned.groupby('fold').canonical_label.nunique().eq(2).all()
