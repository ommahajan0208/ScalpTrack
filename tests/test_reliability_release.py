"""Synthetic release invariants; these tests establish no real-image performance."""

import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
import pytest

from scalptrack import deep
from scalptrack.decision_policy import POLICY_VERSION
from scalptrack.model_release import (
    atomic_json,
    digest,
    inference_fingerprint,
    model_content_identity,
    model_directory,
    promote,
    resolve_active,
    rollback,
    save_candidate,
    sha,
    source_digests,
)
from scalptrack.reliability_release import (
    ROLES,
    claim_evaluation,
    confirmation_report,
    frozen_contract,
    score_manifest,
    validate_roles,
)


@pytest.fixture
def v4(cfg, monkeypatch):
    runtime = {'torch': 'fixture', 'torchvision': 'fixture', 'backbone': deep.BACKBONE}
    monkeypatch.setattr(deep, 'runtime_compatibility', lambda: runtime)
    classes = ['a', 'b']
    policies = {domain: {'version': POLICY_VERSION, 'score_type': 'calibrated_head',
                        'research_only': True, 'healthy_reporting': False,
                        'classes': {c: {'enabled': True, 'threshold': .8} for c in classes},
                        'domains': {domain: {'supported': True, 'ood_threshold': .5}}}
                for domain in ('full_image', 'roi')}
    bundle = {'bundle_version': '4.0', 'model_id': 'fixture-v4', 'backbone': deep.BACKBONE,
              'classes': classes, 'model': FixedHead(),
              'match_scorer': FixedReference(), 'deep_runtime': runtime,
              'preprocessing_version': deep.LETTERBOX_VERSION,
              'expected_input_format': {'color_order': 'RGB', 'dtype': 'uint8', 'shape': ['H', 'W', 3]},
              'score_type': 'calibrated_head', 'score_recipe': {'method': 'sigmoid_group_cv'},
              'reporting_policy': {'version': POLICY_VERSION, 'score_type': 'calibrated_head',
                                   'research_only': True, 'healthy_reporting': False, 'domain_policies': policies},
              'grouping_provenance': {'unit': 'copy_group_not_verified_patient'},
              'inference_config_sha256': inference_fingerprint(cfg), 'training_protocol_digest': 'a' * 64,
              'calibration_manifest_digest': 'b' * 64, 'decision_manifest_digest': 'c' * 64,
              'data_role_digests': dict(zip(ROLES, [c * 64 for c in 'abcde']))}
    bundle['model_content_sha256'] = model_content_identity(bundle)
    return bundle


def test_v4_roundtrip_is_explicit_and_does_not_touch_legacy(v4, cfg, tmp_path):
    legacy = tmp_path / 'legacy.joblib'
    legacy.write_bytes(b'preserved legacy evidence')
    path = save_candidate(v4, cfg, tmp_path / 'candidate')
    restored = joblib.load(path)
    deep.validate_bundle(restored, cfg)
    assert restored['bundle_version'] == '4.0'
    assert legacy.read_bytes() == b'preserved legacy evidence'
    assert json.loads(path.with_suffix('.json').read_text())['artifact_sha256'] == sha(path)
    with pytest.raises(FileExistsError):
        save_candidate(v4, cfg, path.parent)


@pytest.mark.parametrize('field,value', [
    ('score_type', 'probability_of_disease'), ('score_recipe', {}), ('reporting_policy', {}),
    ('model_content_sha256', '0' * 64), ('training_protocol_digest', 'unknown'),
    ('grouping_provenance', {}), ('data_role_digests', {}), ('preprocessing_version', 'unknown'),
])
def test_invalid_v4_metadata_fails_closed(v4, cfg, field, value):
    v4[field] = value
    with pytest.raises(ValueError):
        deep.validate_bundle(v4, cfg)


@pytest.mark.parametrize('enabled,threshold', [(False, .8), (True, None), (True, float('nan')), ('yes', .8)])
def test_invalid_v4_thresholds(v4, cfg, enabled, threshold):
    v4['reporting_policy']['domain_policies']['roi']['classes']['a'] = {'enabled': enabled, 'threshold': threshold}
    with pytest.raises(ValueError, match='threshold'):
        deep.validate_bundle(v4, cfg)


def test_inference_fingerprint_excludes_training_but_tracks_pixel_config(cfg):
    changed = copy.deepcopy(cfg)
    changed.update(root='elsewhere', config_path='elsewhere', seed=987)
    changed['paths']['results'] = 'different'
    changed['deep']['torch_threads'] = 1
    changed['classification']['logreg_C_grid'] = [123]
    changed['classification']['split_fractions'] = [.5, .25, .25]
    assert inference_fingerprint(changed) == inference_fingerprint(cfg)
    changed['pyramids']['levels'] = 123
    assert inference_fingerprint(changed) != inference_fingerprint(cfg)


def test_pointer_promotion_rollback_and_session_identity(v4, cfg, tmp_path, monkeypatch):
    from app import engine
    from app.analysis_state import make_analysis_key
    config = {**cfg, 'root': str(tmp_path)}
    monkeypatch.setattr(engine, 'load_config', lambda _: config)
    base = model_directory(config)
    base.mkdir(parents=True)
    old = save_candidate(v4, config, base / 'old')
    joblib.dump(joblib.load(old), base / 'deep_bundle.joblib')
    old_hash = sha(resolve_active(config))
    old_resources = engine.resource_identity()
    v4['model_id'] = 'new-candidate'
    candidate = save_candidate(v4, config, base / 'reliability' / 'new')
    report = tmp_path / 'report.json'
    evidence = {'candidate_sha256': sha(candidate), 'frozen_contract_digest': frozen_contract(v4),
                'sources': source_digests(),
                'status': 'passed', 'gates': {f'GATE-00{i}': {'status': 'passed'} for i in range(1, 8)}}
    atomic_json(report, evidence)
    record = promote(config, candidate, report)
    assert resolve_active(config) == candidate.resolve()
    assert engine.resource_identity()[1] != old_resources[1]
    key = lambda artifact: make_analysis_key(b'pixels', None, artifact, deep.PREPROCESSING_VERSION, POLICY_VERSION)
    assert key(old_hash) != key(sha(resolve_active(config)))
    rollback(config, record)
    assert sha(resolve_active(config)) == old_hash
    assert engine.resource_identity() == old_resources
    assert key(sha(resolve_active(config))) == key(old_hash)
    assert candidate.is_file()


@pytest.mark.parametrize('status', ['failed', 'unmeasurable', 'inconclusive'])
def test_failed_or_missing_gates_never_promote(v4, cfg, tmp_path, status):
    config = {**cfg, 'root': str(tmp_path)}
    candidate = save_candidate(v4, config, model_directory(config) / 'candidate')
    report = tmp_path / 'report.json'
    atomic_json(report, {'candidate_sha256': sha(candidate), 'status': 'passed',
                        'sources': source_digests(),
                        'frozen_contract_digest': frozen_contract(v4),
                        'gates': {f'GATE-00{i}': {'status': status if i == 7 else 'passed'} for i in range(1, 8)}})
    with pytest.raises(ValueError, match='Promotion blocked'):
        promote(config, candidate, report)
    assert not (model_directory(config) / 'active_model.json').exists()


def test_invalid_pointer_cannot_fall_back_or_escape(cfg, tmp_path):
    config = {**cfg, 'root': str(tmp_path)}
    base = model_directory(config)
    base.mkdir(parents=True)
    (base / 'deep_bundle.joblib').write_bytes(b'legacy')
    atomic_json(base / 'active_model.json', {'path': 'deep_bundle.joblib', 'sha256': '0' * 64})
    with pytest.raises(ValueError, match='pointer'):
        resolve_active(config)
    atomic_json(base / 'active_model.json', {'path': '../outside.joblib', 'sha256': '0' * 64})
    with pytest.raises(ValueError, match='pointer'):
        resolve_active(config)


def test_confirmation_claim_survives_failed_run_and_renamed_manifest(tmp_path):
    claim_evaluation(tmp_path, 'candidate-a', 'confirmation', confirmation_groups=['g'], confirmation_hashes=['h'])
    for identity, groups, hashes in [('candidate-a', ['other'], ['other']), ('candidate-b', ['g'], ['new']),
                                     ('candidate-c', ['new'], ['h'])]:
        with pytest.raises(ValueError, match='consumed'):
            claim_evaluation(tmp_path, identity, 'confirmation', confirmation_groups=groups, confirmation_hashes=hashes)
    claim_evaluation(tmp_path, 'candidate-d', 'confirmation', confirmation_groups=['fresh'], confirmation_hashes=['fresh'])


def test_concurrent_claim_fails_closed(tmp_path):
    (tmp_path / '.claim-lock').mkdir()
    with pytest.raises(FileExistsError):
        claim_evaluation(tmp_path, 'candidate', 'historical')


def test_data_roles_reject_group_or_exact_copy_leakage():
    manifests = {role: pd.DataFrame([{'image_id': role, 'group_id': role, 'source_sha256': role,
                                     'relative_path': 'image.png', 'expected_label': 'a', 'roi_domain': 'full_image',
                                     'source': 'fixture', 'negative_kind': None, 'qualified_review': True}])
                 for role in ROLES}
    validate_roles(manifests)
    for field in ('image_id', 'group_id', 'source_sha256'):
        corrupted = {k: v.copy() for k, v in manifests.items()}
        corrupted['confirmation'][field] = corrupted['fit'][field]
        with pytest.raises(ValueError, match='leakage'):
            validate_roles(corrupted)


def confirmation_rows():
    rows = []
    for domain in ('full_image', 'roi'):
        for label in ('a', 'b', 'healthy', 'unsupported_condition', 'non_scalp'):
            for index in range(40):
                identifier = f'{domain}-{label}-{index}'
                known = label in ('a', 'b')
                rows.append({'image_id': identifier, 'group_id': identifier, 'expected_label': label,
                             'reported_label': label if known else None, 'head_label': label if known else 'a',
                             'roi_domain': domain, 'source': label, 'negative_kind': None if known else label})
    return pd.DataFrame(rows)


def test_confirmation_gates_use_real_support_coverage_and_uncertainty(v4):
    rows = confirmation_rows()
    report = confirmation_report(rows, rows.copy(), v4, replicates=30)
    assert all(g['status'] == 'passed' for g in report['gates'].values())
    assert set(report['slices']) == {'full_image', 'roi', 'healthy', 'unsupported_condition', 'non_scalp'}
    assert report['gates']['GATE-004']['domains']['roi']['classes']['a']['precision_interval']['lower'] == 1


def test_abstaining_everywhere_cannot_pass_release(v4):
    rows = confirmation_rows()
    rows['reported_label'] = None
    report = confirmation_report(rows, None, v4, replicates=10)
    assert report['gates']['GATE-004']['status'] == 'failed'
    assert report['gates']['GATE-006']['status'] == 'failed'
    assert report['gates']['GATE-007']['status'] == 'unmeasurable'
    assert report['gates']['GATE-005']['status'] == 'passed'


def test_coverage_gate_uses_declared_overall_target_with_domain_breakdown(v4):
    rows = confirmation_rows()
    rows.loc[rows.roi_domain == 'roi', 'reported_label'] = None
    report = confirmation_report(rows, None, v4, replicates=5)
    assert report['gates']['GATE-006']['status'] == 'passed'
    assert report['gates']['GATE-006']['supported_conditions']['equal_group']['metrics']['coverage'] == .5
    assert report['gates']['GATE-006']['by_domain']['roi']['equal_group']['metrics']['coverage'] == 0
    assert report['gates']['GATE-004']['status'] == 'failed'


def test_missing_negative_kind_and_roi_support_block_claims(v4):
    rows = confirmation_rows()
    rows = rows[(rows.negative_kind != 'non_scalp') & (rows.roi_domain != 'roi')]
    report = confirmation_report(rows, None, v4, replicates=10)
    assert report['gates']['GATE-005']['status'] == 'unmeasurable'
    assert report['gates']['GATE-004']['domains']['roi']['classes']['a']['status'] == 'unmeasurable'


def test_matched_baseline_regression_is_not_hidden_by_coverage(v4):
    baseline = confirmation_rows()
    rows = baseline.copy()
    rows.loc[rows.expected_label.isin(['a', 'b']), 'head_label'] = 'b'
    report = confirmation_report(rows, baseline, v4, replicates=15)
    assert report['gates']['GATE-007']['status'] == 'failed'
    assert report['gates']['GATE-007']['difference'] < -.02


def test_failed_image_stays_in_evaluation_denominator(tmp_path):
    rows = confirmation_rows().iloc[:1].copy()
    rows['relative_path'], rows['source_sha256'] = 'missing.png', '0' * 64
    result = score_manifest(rows, tmp_path, None, None, tmp_path / 'predictions.jsonl')
    assert len(result) == 1 and result.reported_label.isna().all()
    assert result.verdict.iloc[0] == 'unavailable'
    assert 'error' in result


def test_prepare_records_blockers_without_evaluation(cfg, tmp_path):
    path = Path(__file__).resolve().parents[1] / 'scripts/release_reliability.py'
    spec = importlib.util.spec_from_file_location('release_script', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    destination = tmp_path / 'preparation'
    module.prepare(cfg, destination)
    report = json.loads((destination / 'report.json').read_text())
    assert report['promoted'] is False
    assert report['candidate_sha256'] is None
    assert all(g['status'] == 'unmeasurable' for g in report['gates'].values())


class FixedHead:
    classes_ = np.array(['a', 'b'])

    def predict_proba(self, values):
        return np.tile([.95, .05], (len(values), 1))


class FixedReference:
    match_classes = ['a', 'b']

    def nearest_similarity(self, values):
        return np.full(len(values), .9)

    def healthy_probability(self, values):
        return np.zeros(len(values))

    def __call__(self, values):
        return np.tile([.9, .1], (len(values), 1))


def test_v4_actual_engine_roi_and_saved_content_identity(v4, cfg, tmp_path):
    from PIL import Image

    from app import engine
    v4['model'], v4['match_scorer'] = FixedHead(), FixedReference()
    v4['model_content_sha256'] = model_content_identity(v4)
    artifact = save_candidate(v4, cfg, tmp_path / 'artifact')
    restored = joblib.load(artifact)
    resources = engine.Resources(cfg, restored, None, None, None,
        backbone=SimpleNamespace(embed=lambda images: np.ones((len(images), 1280), np.float32)),
        preprocessing_version=deep.LETTERBOX_VERSION, model_artifact_sha256=sha(artifact))
    path = tmp_path / 'photo.png'
    Image.fromarray(np.random.default_rng(17).integers(0, 255, (180, 320, 3), np.uint8)).save(path)
    rows = pd.DataFrame([{'image_id': 'roi', 'group_id': 'g', 'expected_label': 'a', 'roi_domain': 'roi',
                          'source': 'fixture', 'negative_kind': None, 'relative_path': path.name,
                          'source_sha256': sha(path), 'bbox_xyxy': '[160, 0, 320, 180]'}])
    scored = score_manifest(rows, tmp_path, resources, engine, tmp_path / 'predictions.jsonl')
    assert 'error' not in scored
    assert scored.reported_label.tolist() == ['a']
    result = scored.classification.iloc[0]
    assert result['input']['effective_roi_xyxy'] == [160, 0, 320, 180]
    assert result['input']['preprocessing_version'] == deep.LETTERBOX_VERSION
    assert 'entire ROI' in result['input']['network_preprocessing']
    assert result['research_head_label'] == 'a'
    assert result['score_type'] == 'calibrated_head'
    assert result['model_artifact_sha256'] == sha(artifact)


def test_train_cv_calibration_roles_preserve_group_isolation():
    fitting = pd.DataFrame([{'image_id': str(i), 'group_id': str(i), 'source_sha256': str(i)} for i in range(3)])
    traces = []
    for fold in range(3):
        part = fitting.copy()
        part['calibration_fold'] = fold
        part['role'] = ['sigmoid_fit' if i == fold else 'estimator_fit' for i in range(3)]
        traces.append(part)
    roles = {'fit': fitting, 'calibration': pd.concat(traces)}
    for role in ('decision', 'historical', 'confirmation'):
        roles[role] = pd.DataFrame([{'image_id': role, 'group_id': role, 'source_sha256': role,
                                    'relative_path': 'image.png', 'expected_label': 'a', 'roi_domain': 'full_image',
                                    'source': 'fixture', 'negative_kind': None, 'qualified_review': True}])
    validate_roles(roles)
    roles['calibration'].loc[roles['calibration'].image_id == '0', 'group_id'] = '1'
    with pytest.raises(ValueError, match='leakage|identity'):
        validate_roles(roles)


def test_fitted_sklearn_calibrated_candidate_roundtrips(v4, cfg, tmp_path):
    from scalptrack.reliability_scoring import EmbeddingHead
    from scalptrack.reliability_training import Recipe, feature_matrix, fit_head
    rows = pd.DataFrame({'image_id': [str(i) for i in range(24)], 'group_id': [str(i) for i in range(24)],
                         'canonical_label': ['a'] * 12 + ['b'] * 12})
    embeddings = deep.normalise(np.random.default_rng(17).normal(size=(24, 6)))
    model = fit_head(Recipe(head='logistic_regression', C=.03, weighting='equal_group'),
                     feature_matrix(embeddings, rows.group_id), rows, 17, calibrated=True)
    reference = deep.MatchScorer(EmbeddingHead(model), embeddings, rows.canonical_label.to_numpy())
    reference.calibrate(embeddings, rows.canonical_label.to_numpy())
    v4.update(model=model, match_scorer=reference)
    v4['model_content_sha256'] = model_content_identity(v4)
    path = save_candidate(v4, cfg, tmp_path / 'sklearn')
    restored = joblib.load(path)
    np.testing.assert_allclose(restored['model'].predict_proba(feature_matrix(embeddings, rows.group_id)),
                               model.predict_proba(feature_matrix(embeddings, rows.group_id)))


def test_package_binds_actual_role_provenance_before_saving(v4, cfg, tmp_path):
    spec = importlib.util.spec_from_file_location('release_package_script',
        Path(__file__).resolve().parents[1] / 'scripts/release_reliability.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    roles = tmp_path / 'roles'
    roles.mkdir()
    fit = pd.DataFrame({'image_id': ['0', '1', '2'], 'group_id': ['0', '1', '2'],
                        'source_sha256': ['0' * 64, '1' * 64, '2' * 64]})
    # Non-numeric IDs survive CSV parsing with exactly the same identity type.
    fit['image_id'] = 'image-' + fit.image_id
    fit['group_id'] = 'group-' + fit.group_id
    traces = []
    for fold in range(3):
        part = fit.copy()
        part['calibration_fold'] = fold
        part['role'] = ['sigmoid_fit' if i == fold else 'estimator_fit' for i in range(3)]
        traces.append(part)
    calibration = pd.concat(traces)
    fit.to_csv(roles / 'fit.csv', index=False)
    calibration.to_csv(roles / 'calibration.csv', index=False)
    for number, role in enumerate(('decision', 'historical', 'confirmation'), 3):
        pd.DataFrame([{'image_id': role, 'group_id': role, 'source_sha256': str(number) * 64,
                       'relative_path': 'image.png', 'expected_label': 'a', 'roi_domain': 'full_image',
                       'source': 'fixture', 'negative_kind': None, 'qualified_review': True}]).to_csv(roles / f'{role}.csv', index=False)
    development = tmp_path / 'development'
    development.mkdir()
    reference_path = development / 'reference_scorer.joblib'
    joblib.dump(FixedReference(), reference_path)
    candidate_path = tmp_path / 'candidate.joblib'
    candidate = {'artifact_type': 'research_calibrated_head.v1', 'estimator': FixedHead(),
        'classes': ['a', 'b'], 'recipe': {'head': 'logistic_regression'},
        'preprocessing_version': deep.LETTERBOX_VERSION, 'fit_scope': 'train_only', 'policy': None,
        'promoted': False, 'protocol_digest': 'a' * 64,
        'provenance': {'config_sha256': deep.config_hash(cfg), 'weights_sha256': cfg['deep']['weights_sha256']},
        'fit_membership_digest': digest(fit[['image_id', 'group_id']].sort_values('image_id').to_dict('records')),
        'calibration_membership_digest': digest(calibration[['calibration_fold', 'image_id', 'group_id', 'role']].sort_values(
            ['calibration_fold', 'image_id']).to_dict('records'))}
    joblib.dump(candidate, candidate_path)
    atomic_json(development / 'reference_recipe.json', {'reference_role': 'train_only'})
    atomic_json(development / 'report.json', {'candidate_sha256': sha(candidate_path), 'protocol_digest': 'a' * 64,
        'reference_sha256': sha(reference_path), 'selected_family': 'calibrated_head',
        'results': {'calibrated_head': {'domain_policies': v4['reporting_policy']['domain_policies']}},
        'decision_membership_digest': digest([{'image_id': 'decision', 'group_id': 'decision', 'roi_domain': 'full_image'}])})
    path = module.package(cfg, candidate_path, development, roles, tmp_path / 'packaged')
    deep.validate_bundle(joblib.load(path), cfg)
    training_report, correctness = tmp_path / 'training.json', tmp_path / 'correctness.json'
    atomic_json(training_report, {'candidate_sha256': sha(candidate_path), 'GATE-003': {'passed': False}})
    atomic_json(correctness, {})
    destination = tmp_path / 'blocked-evaluation'
    module.evaluate(cfg, path, path, roles, tmp_path / 'nonexistent-images', destination, training_report, correctness)
    blocked = json.loads((destination / 'report.json').read_text())
    assert blocked['gates']['GATE-003']['status'] == 'failed'
    assert blocked['confirmation_evaluation'] == 'not_run_prerequisite_gates'
    assert not (destination / 'historical.jsonl').exists()
    decision = pd.read_csv(roles / 'decision.csv')
    decision['group_id'] = 'changed-group'
    decision.to_csv(roles / 'decision.csv', index=False)
    with pytest.raises(ValueError, match='actual fitting/calibration/decision provenance'):
        module.package(cfg, candidate_path, development, roles, tmp_path / 'must-not-exist')
    assert not (tmp_path / 'must-not-exist').exists()
