import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from scalptrack.reliability_protocol import freeze_protocol


def evaluator():
    path = Path(__file__).resolve().parents[1] / 'scripts/evaluate_reliability.py'
    spec = importlib.util.spec_from_file_location('evaluate_reliability', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def setup_protocol(tmp_path, cfg):
    cfg = dict(cfg, root=str(tmp_path))
    primary = cfg['datasets']['primary']
    manifests = tmp_path / cfg['paths']['manifests']
    manifests.mkdir(parents=True)
    rows = pd.DataFrame([{'image_id': f'{c}{g}', 'canonical_label': c, 'copy_group_v2': f'{c}{g}',
                          'split_v2': 'train', 'relative_path': f'{c}{g}.png'}
                         for c in ['a', 'b'] for g in range(8)])
    split = manifests / f'{primary}_splits_v2.csv'
    rows.to_csv(split, index=False)
    (manifests / f'{primary}_manifest.csv').write_text('image_id\n')
    protocol = Path(__file__).resolve().parents[1] / 'configs/reliability.yaml'
    frozen = tmp_path / 'frozen'
    freeze_protocol(split, protocol, frozen)
    return cfg, frozen


def test_external_evaluator_maps_roi_uses_shared_engine_and_retains_failed_inputs(tmp_path, cfg, monkeypatch):
    from app import engine

    cfg, frozen = setup_protocol(tmp_path, cfg)
    images = tmp_path / 'images'
    images.mkdir()
    rgb = np.random.default_rng(17).integers(0, 255, (200, 300, 3), dtype=np.uint8)
    Image.fromarray(rgb).save(images / 'good.png')
    (images / 'bad.png').write_bytes(b'corrupt')
    rows = pd.DataFrame({'image_id': ['good', 'bad'], 'relative_path': ['good.png', 'bad.png'],
                         'group_id': ['g1', 'g2'], 'mapped_label': ['a', None],
                         'acquisition_role': 'external_development', 'bbox_xyxy': ['[20,10,220,180]', None],
                         'source': 'external_fixture'})
    manifest = tmp_path / 'external.csv'
    rows.to_csv(manifest, index=False)
    head = SimpleNamespace(classes_=np.array(['a', 'b']), predict_proba=lambda x: np.array([[.8, .2]]))
    embedded = []
    def embed(images):
        embedded.extend(images)
        return np.ones((1, 1280), dtype=np.float32)
    res = SimpleNamespace(model_error=None, model_artifact_sha256='fixture', policy_id='legacy_fixture',
                          preprocessing_version='fixture', backbone=SimpleNamespace(embed=embed),
                          bundle={'match_scorer': SimpleNamespace(head=head, match_classes=['a', 'b'])})
    monkeypatch.setattr(engine, 'load_resources', lambda _: res)
    received = []
    def analyze(image, resources, **kwargs):
        received.append(kwargs)
        x0, y0, x1, y1 = kwargs['roi']
        return {'result': {'classification': {'status': 'ok', 'verdict': 'match', 'reported_label': 'a',
                                             'class_scores': {'a': .9, 'b': .1}, 'top_score': .9,
                                             'accepted_labels': ['a'], 'rejection_reason': None},
                           '_arrays': {'roi_rgb': image[y0:y1, x0:x1]}, 'timings_s': {'total': .1}}}
    monkeypatch.setattr(engine, 'analyze', analyze)
    module = evaluator()
    tables = []
    def summarize(table, classes, destination, **kwargs):
        tables.append(table)
        return destination
    monkeypatch.setattr(module, 'summarize_predictions', summarize)
    module.evaluate_deployed(cfg, frozen, tmp_path / 'out', 'test', manifest, images)
    assert received[0]['roi'] == (20, 10, 220, 180)
    assert received[0]['coordinate_transform']['original_shape'] == [200, 300, 3]
    np.testing.assert_array_equal(embedded[0], rgb[10:180, 20:220])
    result = tables[0].set_index('image_id')
    assert len(result) == 2
    assert result.loc['good', 'head_label'] == 'a'
    assert result.loc['bad', 'verdict'] == 'unavailable'
    assert pd.isna(result.loc['bad', 'reported_label'])
    assert result.loc['bad', 'elapsed_s'] > 0
    assert len((tmp_path / 'out/predictions.jsonl').read_text().splitlines()) == 2


def test_sealed_manifest_rejected_before_resources_or_scoring(tmp_path, cfg, monkeypatch):
    from app import engine

    cfg, frozen = setup_protocol(tmp_path, cfg)
    manifest = tmp_path / 'sealed.csv'
    pd.DataFrame({'acquisition_role': ['sealed_confirmation']}).to_csv(manifest, index=False)
    def forbidden(_):
        pytest.fail('No resources or inference should run for sealed confirmation')
    monkeypatch.setattr(engine, 'load_resources', forbidden)
    with pytest.raises(ValueError, match='external_development'):
        evaluator().evaluate_deployed(cfg, frozen, tmp_path / 'out', 'test', manifest, tmp_path)
    assert not (tmp_path / 'out').exists()


def test_saved_prediction_summary_reports_separate_baselines_and_protocol_bootstrap(tmp_path):
    rows = pd.DataFrame({'image_id': ['a1', 'b1', 'n1'], 'expected_label': ['a', 'b', None],
                         'group_id': ['ga', 'gb', 'gn'], 'reported_label': ['a', None, 'a'],
                         'head_label': ['b', 'b', 'a'], 'legacy_match_label': ['a', 'b', 'a'],
                         'accepted_labels': [['a', 'b'], [], ['a']], 'confidence': [.8, .3, .7],
                         'head_scores': [{'a': .4, 'b': .6}, {'a': .2, 'b': .8}, {'a': .9, 'b': .1}],
                         'class_scores': [{'a': .8, 'b': .7}, {'a': .2, 'b': .3}, {'a': .7, 'b': .1}],
                         'verdict': ['match', 'ood', 'match'], 'roi_domain': 'full_image', 'source': 'fixture'})
    module = evaluator()
    module.summarize_predictions(rows, ['a', 'b'], tmp_path, bootstrap={
        'replicates': 12, 'seed': 17, 'confidence': .95, 'unit': 'whole_connected_group', 'paired': True})
    import json
    report = json.loads((tmp_path / 'metrics.json').read_text())
    assert report['bootstrap']['replicates'] == 12
    assert report['image']['deployed_policy']['coverage'] == 2 / 3
    assert report['image']['head_argmax']['coverage'] == 1
    assert report['image']['head_argmax']['risk_coverage'][0]['threshold'] == .9
    assert report['image']['deployed_policy']['per_class']['b']['candidate_set_fpr'] == .5
    assert report['image']['head_argmax']['per_class']['b']['candidate_set_fpr'] == .5
