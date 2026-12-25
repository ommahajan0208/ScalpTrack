import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def benchmark():
    path = Path(__file__).resolve().parents[1] / 'scripts/benchmark_augmentations.py'
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location('benchmark_augmentations', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_transforms_are_deterministic_bounded_and_leave_original_unchanged():
    mod = benchmark()
    rgb = np.random.default_rng(10).integers(0, 256, (160, 200, 3), dtype=np.uint8)
    before = rgb.copy()
    for name in mod.TRANSFORMS:
        a, metadata = mod.transform(rgb, name, 'case1')
        b, _ = mod.transform(rgb, name, 'case1')
        np.testing.assert_array_equal(a, b)
        assert a.dtype == np.uint8
        assert a.flags.c_contiguous
        if name.startswith('center_crop_'):
            x0, y0, x1, y1 = metadata['crop_xyxy_decoded']
            np.testing.assert_array_equal(a, rgb[y0:y1, x0:x1])
    np.testing.assert_array_equal(rgb, before)
    flipped, _ = mod.transform(rgb, 'horizontal_flip', 'case1')
    restored, _ = mod.transform(flipped, 'horizontal_flip', 'case1')
    np.testing.assert_array_equal(restored, rgb)
    noise1, _ = mod.transform(rgb, 'gaussian_noise_sigma_5', 'case1')
    noise2, _ = mod.transform(rgb, 'gaussian_noise_sigma_5', 'case2')
    assert not np.array_equal(noise1, noise2)
    with pytest.raises(ValueError, match='Unknown'):
        mod.transform(rgb, 'unregistered_augmentation', 'case1')


def test_historical_selection_preserves_group_labels_and_excludes_development():
    mod = benchmark()
    rows = pd.DataFrame([
        ['1', 'g1', 'a', 'test'], ['2', 'g1', 'a', 'test'], ['3', 'g1', 'b', 'test'],
        ['4', 'g2', 'b', 'test'], ['5', 'fit', 'a', 'train'], ['6', 'dev', 'b', 'validation'],
    ], columns=['image_id', 'group_id', 'canonical_label', 'split_v2'])
    selected = mod.historical_representatives(rows)
    assert list(selected.image_id) == ['1', '3', '4']
    assert list(mod.historical_representatives(rows.iloc[::-1]).image_id) == ['1', '3', '4']
    rows.loc[5, 'group_id'] = 'g1'
    with pytest.raises(ValueError, match='overlap'):
        mod.historical_representatives(rows)


def fixture(mod):
    return pd.DataFrame([
        {'image_id': f'{case}:{name}', 'base_image_id': case, 'group_id': group,
         'cohort': 'historical_test', 'expected_label': label, 'head_label': prediction,
         'reported_label': prediction, 'verdict': 'match', 'negative_kind': None, 'eligible': True,
         'transformation': name}
        for case, group, label, prediction in [('a1', 'a', 'a', 'a'), ('a2', 'a', 'a', 'a'), ('b1', 'b', 'b', 'a')]
        for name in mod.TRANSFORMS
    ])


def test_metrics_weight_original_groups_and_keep_failures_in_denominators():
    mod = benchmark()
    rows = fixture(mod)
    failed = rows.base_image_id.eq('b1') & rows.transformation.eq('brightness_110')
    rows.loc[failed, ['head_label', 'reported_label']] = None
    rows.loc[failed, 'eligible'] = False
    rows.loc[failed, 'verdict'] = 'unavailable'
    result = mod.summarize(rows, ['a', 'b'], replicates=40)
    baseline = next(row for row in result if row['transformation'] == 'original')
    changed = next(row for row in result if row['transformation'] == 'brightness_110')
    assert baseline['images'] == 3 and baseline['groups'] == 2
    assert baseline['head_label_agreement']['rate'] == .5
    assert changed['images'] == 3 and changed['eligible'] == 2
    assert changed['head_label_agreement']['rate'] == .5
    assert changed['head_stability']['rate'] == .5


def test_extra_variants_of_an_original_group_do_not_increase_its_weight():
    mod = benchmark()
    rows = fixture(mod)
    before = mod.summarize(rows, ['a', 'b'], replicates=40)
    copies = rows[rows.group_id.eq('a')].copy()
    copies['base_image_id'] += '_copy'
    copies['image_id'] += '_copy'
    after = mod.summarize(pd.concat([rows, copies]), ['a', 'b'], replicates=40)
    for a, b in zip(before, after):
        assert a['head_label_agreement'] == b['head_label_agreement']
        assert a['head_macro_f1'] == pytest.approx(b['head_macro_f1'])


def test_missing_variants_or_changed_annotations_fail_before_reporting():
    mod = benchmark()
    rows = fixture(mod)
    with pytest.raises(ValueError, match='membership'):
        mod.summarize(rows.iloc[1:], ['a', 'b'], replicates=5)
    changed = rows.copy()
    changed.loc[changed.index[-1], 'expected_label'] = 'a'
    with pytest.raises(ValueError, match='labels'):
        mod.summarize(changed, ['a', 'b'], replicates=5)
