import copy

import numpy as np
import pandas as pd
import pytest

from scalptrack.decision_policy import legacy_policy
from scalptrack.reliability_metrics import metrics
from scalptrack.reliability_policy import (
    apply_policy,
    develop_family,
    select_family,
    select_ood,
    threshold_curve,
    validate_development,
)
from scalptrack.reliability_scoring import fit_reference_scorer


@pytest.fixture
def development():
    records = []
    for label in ('a', 'b', 'healthy', 'non_scalp'):
        for i in range(6):
            records.append({'image_id': f'{label}{i}', 'group_id': f'{label}{i}', 'expected_label': label,
                            'role': 'external_development', 'roi_domain': 'full_image', 'source': label,
                            'negative_kind': label if label not in ('a', 'b') else None,
                            'similarity': .9 if label in ('a', 'b') else .3,
                            'scores': {'a': .9 if label == 'a' else .1, 'b': .9 if label == 'b' else .1}})
    return pd.DataFrame(records)


def test_thresholds_support_disabled_and_determinism(development):
    result = threshold_curve(development, 'a')
    assert result['enabled'] and result['threshold'] == .9
    assert result['selection']['recall'] == result['selection']['precision'] == 1
    assert result['selection']['accepted_groups'] == 6
    assert result['curve'][0]['threshold'] is None
    assert result == threshold_curve(development.sample(frac=1, random_state=9), 'a')
    copies = pd.concat([development, development.iloc[:6].assign(image_id=lambda r: r.image_id + '_copy')])
    assert threshold_curve(copies, 'a') == result
    impossible = development.copy()
    impossible['scores'] = [{'a': .9, 'b': .9}] * len(impossible)
    disabled = threshold_curve(impossible, 'a')
    assert not disabled['enabled'] and disabled['threshold'] is None
    assert disabled['disabled_reason']
    insufficient = development.drop(index=[0, 1])
    assert not threshold_curve(insufficient, 'a')['enabled']


@pytest.mark.parametrize('mutation', ['test', 'sealed_confirmation', 'leaked', 'nan', 'class_missing'])
def test_selection_rejects_bad_roles_leakage_and_scores(development, mutation):
    data = development.copy(deep=True)
    excluded = []
    if mutation in ('test', 'sealed_confirmation'):
        data.loc[0, 'role'] = mutation
    elif mutation == 'leaked':
        excluded = [data.group_id.iloc[0]]
    elif mutation == 'nan':
        data.at[0, 'scores'] = {'a': np.nan, 'b': .1}
    else:
        data.at[0, 'scores'] = {'a': .9}
    with pytest.raises(ValueError):
        validate_development(data, ['a', 'b'], excluded)


def test_ood_optimizes_retention_using_actual_singletons(development):
    # Negatives pass both thresholds: candidate-set FPR=1, displayed FPR=0.
    data = development.copy()
    negatives = ~data.expected_label.isin(['a', 'b'])
    data.loc[negatives, 'similarity'] = .9
    for i in data.index[negatives]:
        data.at[i, 'scores'] = {'a': .9, 'b': .9}
    policy = legacy_policy({'a': .5, 'b': .5}, .7)
    selected = select_ood(data, policy, 'full_image')
    assert selected['supported']
    assert selected['selection']['condition_retention'] == 1
    policy['domains']['full_image'] = selected
    predicted = apply_policy(data, policy)
    summary = metrics(predicted, ['a', 'b'], weighting='equal_group')
    assert summary['any_condition_false_report_rate'] == 0
    assert summary['per_class']['a']['candidate_set_fpr'] > summary['per_class']['a']['fpr']
    assert set(predicted.loc[negatives, 'verdict']) == {'ambiguous'}
    missing_negatives = select_ood(data[~negatives], policy, 'full_image')
    assert not missing_negatives['supported']


def test_domain_separation_family_tie_and_coverage(development):
    families = {name: develop_family(development, ['a', 'b'], name) for name in ('legacy_match', 'calibrated_head')}
    result = select_family(families)
    assert result['selected_family'] == 'calibrated_head'
    assert not result['promoted']
    full = families['calibrated_head']['domain_policies']['full_image']
    assert full['domains']['full_image']['supported']
    crop = families['calibrated_head']['domain_policies']['roi']
    assert not crop['domains']['roi']['supported']
    summary = families['calibrated_head']['reports']['full_image']['metrics']
    assert summary['supported_condition_coverage'] == summary['selective_accuracy'] == 1
    assert summary['coverage'] == .5
    assert apply_policy(development.assign(roi_domain='roi'), crop).verdict.eq('unavailable').all()
    assert not full['healthy_reporting']


def test_ood_cutoff_rejects_negative_singletons(development):
    data = development.copy()
    for i in data.index[~data.expected_label.isin(['a', 'b'])]:
        data.at[i, 'scores'] = {'a': .9, 'b': .1}
    selected = select_ood(data, legacy_policy({'a': .5, 'b': .5}, .7), 'full_image')
    assert selected['ood_threshold'] == .9
    assert selected['selection']['negative_false_report_rate'] == 0


def test_reference_fit_and_cv_are_group_disjoint_and_ignore_development_labels():
    rng = np.random.default_rng(17)
    rows = pd.DataFrame([{'image_id': f'{c}{g}', 'group_id': f'{c}{g}', 'canonical_label': c, 'split_v2': 'train'}
                         for c in ('a', 'b') for g in range(18)])
    embeddings = rng.normal(size=(len(rows), 4))
    embeddings[:18, 0] += 5
    embeddings[18:, 1] += 5
    recipe = {'head': 'logistic_regression', 'C': .03, 'weighting': 'equal_group'}
    scorer, report = fit_reference_scorer(embeddings, rows, recipe, weights=(0., 10.))
    trace = pd.DataFrame(report['allocations'])
    for (_, _), part in trace.groupby(['weight', 'fold']):
        assert part.groupby('group_id').role.nunique().max() == 1
    final = trace[trace.fold == 'final']
    assert not set(final[final.role == 'reference_cdf'].group_id) & set(trace[trace.fold != 'final'].group_id)
    before = copy.deepcopy(scorer.reference)
    values = scorer(embeddings[:2])
    assert values.shape == (2, 2)
    for label in before:
        np.testing.assert_equal(scorer.reference[label], before[label])
    with pytest.raises(ValueError, match='TRAIN'):
        fit_reference_scorer(embeddings, rows.assign(split_v2='validation'), recipe)


@pytest.mark.parametrize('with_roi', [False, True])
def test_development_command_round_trips_research_evidence(tmp_path, cfg, monkeypatch, with_roi):
    import importlib.util
    import json
    from pathlib import Path

    import joblib
    from PIL import Image

    from scalptrack.deep import PREPROCESSING_VERSION, config_hash
    from scalptrack.reliability_protocol import freeze_protocol, load_frozen
    from scalptrack.reliability_training import Recipe, feature_matrix, fit_head

    root = Path(cfg['root'])
    monkeypatch.syspath_prepend(str(root / 'scripts'))
    spec = importlib.util.spec_from_file_location('development_script_test', root / 'scripts/develop_reporting_policy.py')
    command = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(command)
    image = tmp_path / 'image.png'
    Image.fromarray(np.random.default_rng(8).integers(0, 255, (160, 160, 3), dtype=np.uint8)).save(image)
    members = pd.DataFrame([{'image_id': f'{label}{i}', 'copy_group_v2': f'{label}{i}',
                             'canonical_label': label, 'split_v2': 'train' if i < 18 else 'validation',
                             'relative_path': str(image)} for label in ('a', 'b') for i in range(24)])
    split = tmp_path / 'splits.csv'
    members.to_csv(split, index=False)
    frozen = tmp_path / 'protocol'
    freeze_protocol(split, root / 'configs/reliability.yaml', frozen)
    identity, _ = load_frozen(frozen)
    rows = pd.read_csv(frozen / 'memberships.csv')
    train = rows[rows.split_v2 == 'train'].sort_values('image_id').reset_index(drop=True)
    embeddings = np.random.default_rng(17).normal(size=(len(train), 4))
    model = fit_head(Recipe('logistic_regression', .03, 'equal_group'),
                     feature_matrix(embeddings, train.group_id), train, 17, calibrated=True)
    candidate = tmp_path / 'candidate.joblib'
    joblib.dump({'artifact_type': 'research_calibrated_head.v1', 'fit_scope': 'train_only', 'policy': None,
                 'estimator': model, 'classes': ['a', 'b'], 'protocol_digest': identity['protocol_digest'],
                 'preprocessing_version': PREPROCESSING_VERSION,
                 'provenance': {'config_sha256': config_hash(cfg), 'weights_sha256': cfg['deep']['weights_sha256']}}, candidate)
    monkeypatch.setattr(command, 'load_or_compute', lambda *args, **kwargs: (train.image_id.to_list(), embeddings))

    class Backbone:
        def __init__(self, *args, **kwargs):
            pass

        def embed(self, images):
            return np.tile([1., .1, .1, .1], (len(images), 1))

    monkeypatch.setattr(command.deep, 'Backbone', Backbone)
    out = tmp_path / 'development'
    external = None
    if with_roi:
        external = tmp_path / 'external.csv'
        pd.DataFrame([{'image_id': 'external_roi', 'group_id': 'external_subject', 'relative_path': image.name,
                       'mapped_label': 'a', 'acquisition_role': 'external_development', 'source': 'fixture',
                       'roi_domain': 'manually_annotated_roi', 'negative_kind': None,
                       'bbox_xyxy': '[0,0,128,160]', 'review_status': 'qualified_reviewed',
                       'reviewer': 'fixture_review', 'annotation_provenance': 'synthetic_test_only'}]).to_csv(external, index=False)
    command.run(cfg, frozen, out, candidate_path=candidate, external_manifest=external, image_root=tmp_path)
    report = json.loads((out / 'report.json').read_text())
    assert report['status'] == 'unsupported' and report['promoted'] is False
    assert report['candidate_sha256'] == command.sha(candidate)
    assert set(report['results']) == {'legacy_match', 'calibrated_head'}
    for name in report['results']:
        scores = pd.read_json(out / f'{name}_scores.jsonl', lines=True)
        assert set(scores.role) == ({'validation', 'external_development'} if with_roi else {'validation'})
        if with_roi:
            crop = scores[scores.image_id == 'external_roi'].iloc[0]
            assert crop.roi_domain == 'roi'
            assert crop.classification_input['effective_roi_xyxy'] == [0, 0, 128, 160]
        policy = report['results'][name]['domain_policies']['full_image']
        assert not policy['domains']['full_image']['supported']  # No real negatives.
        predictions = pd.read_json(out / f'{name}_full_image_decisions.jsonl', lines=True)
        assert predictions.verdict.eq('unavailable').all()
    restored = joblib.load(out / 'reference_scorer.joblib')
    assert restored(embeddings[:2]).shape == (2, 2)
    with pytest.raises(FileExistsError):
        command.run(cfg, frozen, out, candidate_path=candidate)
