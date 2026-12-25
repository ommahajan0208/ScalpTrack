import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import yaml

from scalptrack import deep
from scalptrack.reliability_probes import ReviewedROIProbes, lesion_visibility, perturbations
from scalptrack.reliability_protocol import freeze_protocol
from scalptrack.reliability_training import (
    GroupWeightedHead,
    Recipe,
    candidate_recipes,
    feature_matrix,
    fit_head,
    fitting_weights,
    probability_metrics,
    run_experiment,
    selection_key,
    validate_inputs,
)


@pytest.fixture
def experiment(tmp_path):
    protocol = yaml.safe_load(Path('configs/reliability.yaml').read_text())
    protocol.update(outer_folds=3, inner_folds=3)
    protocol['candidates']['logistic_regression_C'] = [.03]
    protocol['candidates']['linear_svc_C'] = [.1]
    protocol['bootstrap']['replicates'] = 20
    config = tmp_path / 'protocol.yaml'
    config.write_text(yaml.safe_dump(protocol))
    rows = pd.DataFrame([{'image_id': f'{c}{g}{v}', 'canonical_label': c, 'copy_group_v2': f'{c}{g}',
                          'relative_path': f'{c}/{g}/{v}.jpg', 'split_v2': 'train'}
                         for c in ['a', 'b', 'c'] for g in range(9) for v in range(2)])
    rows.loc[len(rows)] = ['validation', 'a', 'validation', 'validation.jpg', 'validation']
    rows.loc[len(rows)] = ['test', 'b', 'test', 'test.jpg', 'test']
    split = tmp_path / 'split.csv'
    rows.to_csv(split, index=False)
    frozen = tmp_path / 'frozen'
    freeze_protocol(split, config, frozen)
    train = pd.read_csv(frozen / 'memberships.csv').query("split_v2 == 'train'").sort_values('image_id').reset_index(drop=True)
    rng = np.random.default_rng(42)
    x = np.eye(3)[pd.Categorical(train.canonical_label).codes] + rng.normal(0, .1, (len(train), 3))
    embeddings = {g: (train.image_id.to_numpy(), x.copy()) for g in deep.PREPROCESSING_VERSIONS}
    return frozen, embeddings, train


def test_registered_grid_has_27_recipes():
    grid = candidate_recipes(yaml.safe_load(Path('configs/reliability.yaml').read_text()))
    assert len(grid) == 27
    assert len({r.experiment_id for r in grid}) == 27


@pytest.mark.parametrize('mode', ['equal_group', 'equal_class_equal_group'])
def test_group_weighting_and_duplicate_invariance(mode):
    y, groups = np.array(['a', 'a', 'b', 'b']), np.array(['a1', 'a2', 'b1', 'b1'])
    sw, hw = fitting_weights(y, groups, mode)
    assert sw.mean() == pytest.approx(1)
    assert np.allclose(sw, hw)
    totals = pd.Series(hw).groupby(groups).sum()
    if mode == 'equal_group':
        assert totals.nunique() == 1
    else:
        assert hw[y == 'a'].sum() == pytest.approx(hw[y == 'b'].sum())
    yy, gg = np.r_[y, y[groups == 'b1']], np.r_[groups, groups[groups == 'b1']]
    _, duplicated = fitting_weights(yy, gg, mode)
    before = totals / totals.sum()
    after = pd.Series(duplicated).groupby(gg).sum()
    np.testing.assert_allclose(before, after / after.sum())


def test_existing_weighting_keeps_scaler_uniform_and_balances_head():
    sw, hw = fitting_weights(['a', 'a', 'b'], ['1', '2', '3'], 'existing_image_class_balanced')
    assert np.array_equal(sw, [1, 1, 1])
    assert hw[0] + hw[1] == pytest.approx(hw[2])


def test_scaler_and_head_receive_subset_weights():
    X = np.array([[1., 0], [2., 0], [10., 1], [11., 2], [12., 2]])
    y = np.array(['a', 'a', 'b', 'b', 'b'])
    model = GroupWeightedHead(weighting='equal_group').fit(X, y)
    sw, _ = fitting_weights(y, X[:, -1], 'equal_group')
    np.testing.assert_allclose(model.scaler_.mean_, np.average(X[:, :-1], axis=0, weights=sw))
    # Group codes are excluded from features and may change during inference.
    altered = X.copy()
    altered[:, -1] = 9999
    np.testing.assert_allclose(model.predict_proba(X), model.predict_proba(altered))


@pytest.mark.parametrize('head', ['logistic_regression', 'linear_svc'])
def test_calibration_uses_explicit_group_disjoint_folds(experiment, head):
    _, embeddings, rows = experiment
    X = feature_matrix(embeddings[deep.PREPROCESSING_VERSION][1], rows.group_id)
    trace = []
    model = fit_head(Recipe(head, .03, 'equal_group'), X, rows, 17, calibrated=True, fold_sink=trace)
    traced = pd.DataFrame(trace)
    for _, fold in traced.groupby('calibration_fold'):
        fitting = fold[fold.role == 'estimator_fit']
        held = fold[fold.role == 'sigmoid_fit']
        assert not set(fitting.group_id) & set(held.group_id)
        assert set(fitting.image_id) | set(held.image_id) == set(rows.image_id)
    assert len(model.calibrated_classifiers_) == 3
    np.testing.assert_allclose(model.predict_proba(X).sum(1), 1)


def test_no_validation_or_test_embeddings_and_preflight_before_fitting(experiment, tmp_path):
    frozen, embeddings, _ = experiment
    wrong = dict(embeddings)
    ids, X = wrong[deep.LETTERBOX_VERSION]
    wrong[deep.LETTERBOX_VERSION] = (np.concatenate([ids, ['validation']]), np.vstack([X, X[:1]]))
    destination = tmp_path / 'rejected'
    with pytest.raises(ValueError, match='exactly frozen TRAIN'):
        run_experiment(frozen, destination, wrong)
    assert not destination.exists()
    wrong[deep.LETTERBOX_VERSION] = (ids[:-1], X[:-1])
    with pytest.raises(ValueError, match='exactly frozen TRAIN'):
        validate_inputs(frozen, wrong)


def test_selection_ties_follow_declared_order():
    score = {'macro_f1': .6, 'worst_class_fpr': .2, 'warm_latency_s': .01, 'experiment_id': 'b'}
    assert selection_key({**score, 'macro_f1': .7}) < selection_key(score)
    assert selection_key({**score, 'worst_class_fpr': .1}) < selection_key(score)
    assert selection_key({**score, 'warm_latency_s': .001}) < selection_key(score)
    assert selection_key({**score, 'experiment_id': 'a'}) < selection_key(score)


def test_probability_metrics_and_reliability_bins():
    rows = pd.DataFrame({'image_id': ['a', 'b'], 'group_id': ['a', 'b'], 'expected_label': ['a', 'b'],
                         'probabilities': [[.75, .25], [.25, .75]]})
    report = probability_metrics(rows, ['a', 'b'])
    assert report['log_loss'] == pytest.approx(-np.log(.75))
    assert report['multiclass_brier'] == pytest.approx(.125)
    for bins in report['reliability'].values():
        assert sum(b['images'] for b in bins) == 2
        assert any(b['mean_probability'] is None for b in bins)


def test_nested_runner_all_seeds_offline_roundtrip_and_failure_retains_baseline(experiment, tmp_path):
    frozen, embeddings, train = experiment
    destination = tmp_path / 'run'
    report = run_experiment(frozen, destination, embeddings, provenance={'test_only': True})
    assert report['promoted'] is False
    assert report['GATE-003']['passed'] is False
    assert report['GATE-003']['outcome'] == 'inconclusive_retain_frozen_baseline'
    assert {r['seed'] for r in report['per_seed']} == {17, 42, 73}
    predictions = pd.read_json(destination / 'outer_predictions.jsonl', lines=True)
    for _, part in predictions.groupby(['seed', 'stage', 'geometry']):
        if part.stage.iloc[0] == 'all_candidates':
            for _, candidate in part.groupby('experiment_id'):
                assert not candidate.image_id.duplicated().any()
                assert set(candidate.image_id) == set(train.image_id)
        else:
            assert not part.image_id.duplicated().any()
            if part.stage.iloc[0].startswith('geometry_'):
                assert set(part.image_id) == set(train.image_id)
    for _, part in predictions[predictions.stage.str.startswith('nested_')].groupby(['seed', 'stage']):
        assert not part.image_id.duplicated().any()
        assert set(part.image_id) == set(train.image_id)
    assert not {'validation', 'test'} & set(predictions.image_id)
    candidate = joblib.load(destination / 'candidate.joblib')
    assert candidate['policy'] is None and candidate['promoted'] is False
    assert candidate['artifact_type'] == 'research_calibrated_head.v1'
    trace = pd.read_csv(destination / 'calibration_folds.csv')
    folds = pd.read_csv(frozen / 'folds.csv')
    for (seed, outer, _geometry), part in trace.groupby(['seed', 'outer_fold', 'geometry']):
        held = folds[(folds.seed == seed) & (folds.outer_fold == outer) & (folds.role == 'outer_evaluation')]
        assert not set(part.group_id) & set(held.group_id)
    assert json.loads((destination / 'experiment.json').read_text())['provenance'] == {'test_only': True}
    with pytest.raises(FileExistsError):
        run_experiment(frozen, destination, embeddings)


def test_letterbox_preserves_edges_and_has_mean_padding():
    rgb = np.zeros((160, 640, 3), np.uint8)
    rgb[:, :80, 0] = 255
    letter = deep.preprocess_image(rgb, deep.LETTERBOX_VERSION)
    center = deep.preprocess_image(rgb)
    assert letter.shape == center.shape == (3, 224, 224)
    assert letter.dtype == np.float32
    np.testing.assert_array_equal(letter[:, :80], 0)
    assert letter[0].max() > 1 and center[0].max() < 0
    assert lesion_visibility(rgb.shape, (0, 0, 80, 160), deep.LETTERBOX_VERSION) == 1
    assert lesion_visibility(rgb.shape, (0, 0, 80, 160), deep.PREPROCESSING_VERSION) == 0
    with pytest.raises(ValueError):
        deep.preprocess_image(rgb, 'unknown')


def test_stress_probes_preserve_source_and_roi_annotations_are_required(experiment):
    rgb = np.full((128, 256, 3), 100, np.uint8)
    probes = perturbations(rgb)
    assert set(probes) == {'roi', 'lighting_minus', 'lighting_plus', 'blur', 'border_occlusion'}
    assert (rgb == 100).all()
    assert probes['lighting_plus'].mean() > rgb.mean() > probes['lighting_minus'].mean()
    assert len({p.shape for p in probes.values()}) == 1
    _, _, train = experiment
    members = train.assign(split_v2='train')
    records = pd.DataFrame([{'image_id': 'validation', 'roi_xyxy': '[0,0,128,128]',
                             'lesion_xyxy': '[0,0,10,10]', 'review_status': 'qualified_reviewed',
                             'reviewer': 'human', 'annotation_provenance': 'manual'}])
    with pytest.raises(ValueError, match='only frozen TRAIN'):
        ReviewedROIProbes({}, records, members)
    records.loc[0, 'image_id'] = train.iloc[0].image_id
    records.loc[0, 'review_status'] = 'pending'
    with pytest.raises(ValueError, match='Qualified review'):
        ReviewedROIProbes({}, records, members)


@pytest.mark.integration
def test_local_frozen_backbone_supports_both_geometries(cfg):
    backbone = deep.Backbone(Path(cfg['root']) / cfg['deep']['weights_path'], cfg['deep']['weights_sha256'],
                             cfg['deep'].get('torch_threads'))
    rgb = np.zeros((160, 640, 3), np.uint8)
    rgb[:, :, 2] = 180
    rgb[:, :100, 0] = 255
    center = backbone.embed([rgb])
    backbone.preprocessing_version = deep.LETTERBOX_VERSION
    letterbox = backbone.embed([rgb])
    assert center.shape == letterbox.shape == (1, deep.EMBED_DIM)
    np.testing.assert_allclose(np.linalg.norm(letterbox, axis=1), 1, atol=1e-5)
    assert not np.allclose(center, letterbox)
