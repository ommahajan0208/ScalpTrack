import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def study():
    path = Path(__file__).resolve().parents[1] / 'scripts/experimental_scin_study.py'
    spec = importlib.util.spec_from_file_location('experimental_scin_study', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_source_selection_preserves_ambiguity_anatomy_and_healthy_uncertainty():
    mod = study()
    cases = pd.DataFrame([
        {'case_id': 'positive', 'body_parts_head_or_neck': 'YES'},
        {'case_id': 'ambiguous', 'body_parts_head_or_neck': 'YES'},
        {'case_id': 'healthy_self_report', 'body_parts_head_or_neck': 'YES', 'related_category': 'LOOKS_HEALTHY'},
        {'case_id': 'limb', 'body_parts_arm': 'YES'},
        {'case_id': 'mixed_site', 'body_parts_head_or_neck': 'YES', 'body_parts_arm': 'YES'},
        {'case_id': 'sensitive', 'body_parts_leg': 'YES', 'body_parts_genitalia_or_groin': 'YES'},
        {'case_id': 'broad_tinea', 'body_parts_head_or_neck': 'YES'},
    ])
    cases['release'] = '1.0.0'
    cases['image_1_path'] = cases.case_id.map(lambda case: f'dataset/images/{case}.png')
    labels = pd.DataFrame({'case_id': cases.case_id,
                           'weighted_skin_condition_label': ["{'Psoriasis': 0.7, 'Eczema': 0.3}",
                               "{'Psoriasis': 0.5, 'Folliculitis': 0.5}", '{}', '{}', '{}', '{}', "{'Tinea': 1.0}"]})
    selected = mod.select_cases(cases, labels)
    assert set(selected.case_id) == {'positive', 'limb'}
    assert selected.set_index('case_id').loc['positive', 'evidence_scope'] == 'head_neck_proxy_not_confirmed_scalp'
    assert selected.set_index('case_id').loc['limb', 'negative_kind'] == 'non_scalp'
    reversed_rows = mod.select_cases(cases.iloc[::-1], labels.iloc[::-1])
    pd.testing.assert_frame_equal(selected, reversed_rows)


def test_crop_is_mechanical_exact_and_stays_inside_original():
    mod = study()
    rgb = np.random.default_rng(42).integers(0, 256, (240, 320, 3), dtype=np.uint8)
    roi, crop = mod.central_roi(rgb)
    assert roi == (40, 30, 280, 210)
    np.testing.assert_array_equal(crop, rgb[30:210, 40:280])
    crop[:] = 0
    assert np.any(rgb[30:210, 40:280])


def test_holdout_claim_survives_relabeling_or_renamed_cases(tmp_path):
    mod = study()
    rows = pd.DataFrame({'case_id': ['case1'], 'file_hash': ['content1']})
    mod.claim_holdout(rows, tmp_path / 'registry')
    with pytest.raises(ValueError, match='already consumed'):
        mod.claim_holdout(pd.DataFrame({'case_id': ['renamed'], 'file_hash': ['content1']}), tmp_path / 'registry')
    with pytest.raises(ValueError, match='already consumed'):
        mod.claim_holdout(pd.DataFrame({'case_id': ['case1'], 'file_hash': ['changed']}), tmp_path / 'registry')


def test_holdout_cannot_select_thresholds():
    mod = study()
    with pytest.raises(ValueError, match='Only development'):
        mod.develop(pd.DataFrame({'acquisition_role': ['sealed_confirmation']}), ['a'], 'legacy_match')


def test_failed_images_remain_in_development_coverage_denominator():
    mod = study()
    rows = pd.DataFrame([
        {'image_id': str(i), 'group_id': str(i), 'acquisition_role': 'external_development',
         'expected_label': 'a' if i < 6 else None, 'negative_kind': None if i < 6 else 'non_scalp',
         'eligible': True, 'similarity': .9 if i < 6 else .2,
         'legacy_match': {'a': .95 if i < 6 else .1}}
        for i in range(12)
    ] + [{'image_id': 'failure', 'group_id': 'failure', 'acquisition_role': 'external_development',
          'expected_label': 'a', 'negative_kind': None, 'eligible': False,
          'legacy_match': {}, 'similarity': None}])
    result = mod.develop(rows, ['a'], 'legacy_match')
    assert result['policy']['classes']['a']['enabled']
    assert result['metrics']['images'] == 13
    assert result['metrics']['coverage'] == pytest.approx(6 / 13)
    assert result['metrics']['per_class']['a']['recall'] == pytest.approx(6 / 7)


def test_zero_observed_false_reports_do_not_imply_zero_population_risk():
    mod = study()
    rows = pd.DataFrame({'group_id': [str(i) for i in range(100)],
                         'negative_kind': 'non_scalp', 'reported_label': None})
    interval = mod.negative_group_interval(rows)
    assert interval['rate'] == 0
    assert interval['lower'] == pytest.approx(0, abs=1e-15)
    assert 0 < interval['upper'] < .04


def test_negative_interval_is_unavailable_for_a_positive_only_cohort():
    mod = study()
    rows = pd.DataFrame({'group_id': ['one'], 'negative_kind': [None], 'reported_label': ['a']})
    result = mod.negative_group_interval(rows)
    assert result['groups'] == 0
    assert result['lower'] is None and result['upper'] is None
