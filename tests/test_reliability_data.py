import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image


def script(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parents[1] / f'scripts/{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_images(root):
    root.mkdir()
    for i in range(3):
        Image.fromarray(np.random.default_rng(i).integers(0, 256, (140, 180, 3), dtype=np.uint8)).save(root / f'{i}.png')
    (root / 'copy.png').write_bytes((root / '0.png').read_bytes())


def test_external_identity_copy_roles_provenance_roi_and_unknown_mapping(tmp_path):
    mod = script('ingest_external_dataset')
    root = tmp_path / 'source'
    make_images(root)
    manifest = mod.build_external_manifest(root, 'external', source_url='fixture', license_name='fixture', version='1')
    metadata = pd.DataFrame({'relative_path': ['0.png', '1.png'], 'patient_id': ['subject1', 'subject1'],
                             'bbox_xyxy': ['[1, 2, 160, 130]', None],
                             'annotation_provenance': ['manual reviewer', None],
                             'review_status': ['qualified_reviewed', None], 'reviewer': ['reviewer1', None],
                             'requested_role': ['sealed_confirmation', None]})
    result = mod.assign_external_roles(manifest, root, metadata=metadata, supported_classes=['a'])
    bypath = result.set_index('relative_path')
    assert bypath.loc['0.png', 'acquisition_role'] == bypath.loc['1.png', 'acquisition_role'] == 'sealed_confirmation'
    assert bypath.loc['copy.png', 'group_id'] == bypath.loc['0.png', 'group_id']
    assert result.image_id.is_unique
    assert result.mapped_label.isna().all()
    assert bypath.loc['0.png', 'roi_domain'] == 'manually_annotated_roi'
    assert bypath.loc['0.png', 'review_status'] == 'qualified_reviewed'
    assert bypath.loc['0.png', 'reviewer'] == 'reviewer1'
    assert json.loads(bypath.loc['0.png', 'bbox_xyxy']) == [1, 2, 160, 130]
    metadata.loc[1, 'requested_role'] = 'external_development'
    with pytest.raises(ValueError, match='Conflicting'):
        mod.assign_external_roles(manifest, root, metadata=metadata)
    metadata.loc[1, 'requested_role'] = None
    metadata.loc[0, 'bbox_xyxy'] = '[0, 0, 900, 900]'
    with pytest.raises(ValueError, match='outside'):
        mod.assign_external_roles(manifest, root, metadata=metadata)


def test_cross_split_near_and_exact_copy_quarantine(tmp_path):
    mod = script('ingest_external_dataset')
    root = tmp_path / 'source'
    make_images(root)
    oldroot = tmp_path / 'old'
    oldroot.mkdir()
    # Rotated copy is detected by dihedral near-copy hashing across historic splits.
    with Image.open(root / '1.png') as im:
        im.transpose(Image.Transpose.ROTATE_90).save(oldroot / 'old.png')
    manifest = mod.build_external_manifest(root, 'new', source_url='fixture', license_name='fixture', version='1')
    existing = pd.DataFrame({'relative_path': ['old.png'], 'split_v2': ['test']})
    result = mod.assign_external_roles(manifest, root, existing=existing, existing_root=oldroot)
    assert result.set_index('relative_path').loc['1.png', 'acquisition_role'] == 'quarantined_existing_overlap'


def test_parent_crop_links_cannot_split_roles(tmp_path):
    mod = script('ingest_external_dataset')
    root = tmp_path / 'source'
    make_images(root)
    manifest = mod.build_external_manifest(root, 'new', source_url='fixture', license_name='fixture', version='1')
    parent = manifest.set_index('relative_path').loc['0.png', 'image_id']
    metadata = pd.DataFrame({'relative_path': ['0.png', '2.png'], 'parent_image_id': [None, parent],
                             'requested_role': ['sealed_confirmation', 'external_development']})
    with pytest.raises(ValueError, match='Conflicting'):
        mod.assign_external_roles(manifest, root, metadata=metadata)


def test_gallery_limits_independent_groups_and_forbids_any_nontrain_rows():
    mod = script('reliability_data_review')
    members = pd.DataFrame([{'image_id': str(i), 'split_v2': 'train', 'canonical_label': 'a',
                             'group_id': f'g{i // 2}', 'relative_path': f'{i}.png'} for i in range(30)])
    predictions = pd.DataFrame({'image_id': members.image_id, 'head_label': 'b', 'expected_label': 'a',
                                'wrong_class_margin': np.arange(30)})
    gallery = mod.select_gallery(predictions, members)
    assert len(gallery) == gallery.group_id.nunique() == 5
    assert gallery.iloc[0].image_id == '29'
    members.loc[0, 'split_v2'] = 'test'
    with pytest.raises(ValueError, match='training membership'):
        mod.select_gallery(predictions, members)
