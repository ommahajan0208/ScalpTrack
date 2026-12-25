"""Training-only baseline OOF error gallery and honest pending qualified-review queue."""

from __future__ import annotations

import hashlib
import html
import json
import os
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from scalptrack.config import project_path
from scalptrack.deep import normalise


def local_image_url(path, destination):
    return quote(os.path.relpath(path.resolve(), destination.resolve()).replace('\\', '/'), safe='/')


def select_gallery(predictions, memberships):
    """Require exactly one TRAIN-only out-of-fold prediction per image."""
    if predictions.image_id.duplicated().any():
        raise ValueError('Select one predeclared seed; predictions must be unique per image')
    allowed = memberships[memberships.split_v2 == 'train']
    if set(predictions.image_id) != set(allowed.image_id):
        raise ValueError('Gallery requires exactly the training membership; sealed/exposed heldouts forbidden')
    rows = predictions.merge(allowed[['image_id', 'group_id', 'canonical_label', 'relative_path']],
                             on='image_id', validate='one_to_one')
    if not (rows.expected_label == rows.canonical_label).all():
        raise ValueError('Expected labels differ from frozen membership')
    rows['category'] = np.where(rows.head_label != rows.expected_label, 'wrong_head_label', 'correct_head_label')
    rows = rows.sort_values(['wrong_class_margin', 'group_id', 'image_id'], ascending=[False, True, True])
    rows = rows.drop_duplicates(['canonical_label', 'category', 'group_id'])
    return rows.groupby(['canonical_label', 'category'], sort=True).head(5)


def build_review_queue(memberships, manifest):
    train = memberships[(memberships.split_v2 == 'train') & (memberships.canonical_label == 'telogen_effluvium')]
    metadata = manifest.set_index('image_id')
    records = []
    for group, part in train.groupby('group_id', sort=True):
        ids = sorted(part.image_id)
        hashes = metadata.loc[ids, 'file_hash'].dropna()
        group_metadata = metadata.loc[ids]
        records.append({'group_id': group, 'copy_groups': '|'.join(sorted(part.copy_group_v2.unique())),
                        'canonical_label': 'telogen_effluvium', 'image_ids': '|'.join(ids),
                        'relative_paths': '|'.join(sorted(part.relative_path)), 'images': len(ids),
                        'unique_exact_hashes': hashes.nunique(), 'hashes_available': len(hashes),
                        'unreadable_images': int((~group_metadata.readable.fillna(False).astype(bool)).sum()) if 'readable' in group_metadata else None,
                        'images_below_classification_minimum': int((group_metadata[['width_px', 'height_px']].min(axis=1) < 128).sum()) if 'width_px' in group_metadata else None,
                        'group_boundary_check': 'pass_frozen_connected_groups_disjoint',
                        'duplicate_grouping_review': 'pending_qualified_review',
                        'image_suitability': 'not_reviewed', 'label_ambiguity': 'not_reviewed',
                        'decision': 'pending', 'reason': 'Automated inventory only; copy identity, suitability and labels require human review',
                        'reviewer': '', 'review_date': '', 'annotation_provenance': 'original_kaggle_folder_label_unadjudicated'})
    return pd.DataFrame(records)


def training_gallery(cfg, frozen: Path, destination: Path):
    from embed_dataset import load_or_compute

    from scalptrack.reliability_protocol import load_frozen

    identity, protocol = load_frozen(frozen)
    recipe = protocol['development_gallery_baseline']
    folds = pd.read_csv(frozen / 'folds.csv')
    memberships = pd.read_csv(frozen / 'memberships.csv')
    source = cfg['datasets']['primary']
    manifest = pd.read_csv(project_path(cfg, 'manifests', f'{source}_manifest.csv'))
    # Fixed pretrained embeddings only; load_or_compute validates content and preprocessing.
    ids, embeddings = load_or_compute(cfg, source)
    embedding_by_id = dict(zip(ids, embeddings))
    train = memberships[memberships.split_v2 == 'train'].sort_values('image_id').reset_index(drop=True)
    x = normalise(np.stack([embedding_by_id[i] for i in train.image_id]))
    y = train.canonical_label.to_numpy()
    selected = folds[folds.seed == recipe['seed']]
    if selected.empty:
        raise ValueError('Predeclared gallery seed is absent from frozen folds')
    destination.mkdir(parents=True, exist_ok=False)
    definition = {'recipe': recipe, 'protocol_digest': identity['protocol_digest'],
                  'scope': 'training_only_outer_fold_fixed_head_baseline_no_candidate_selection',
                  'scorer': 'head_argmax_only_no_legacy_references_or_validation_thresholds',
                  'embedding_digest': hashlib.sha256(x.tobytes()).hexdigest()}
    (destination / 'experiment.json').write_text(json.dumps(definition, indent=2), encoding='utf-8')
    records = []
    with threadpool_limits(limits=2):
        for fold in sorted(selected.outer_fold.unique()):
            evaluation_ids = set(selected[(selected.outer_fold == fold) & (selected.role == 'outer_evaluation')].image_id)
            take = train.image_id.isin(evaluation_ids).to_numpy()
            if set(train.loc[take, 'group_id']) & set(train.loc[~take, 'group_id']):
                raise ValueError('Outer-fold group leakage')
            model = make_pipeline(StandardScaler(), LogisticRegression(C=recipe['C'], class_weight='balanced',
                                                                       max_iter=3000, random_state=recipe['seed']))
            model.fit(x[~take], y[~take])
            scores = model.predict_proba(x[take])
            classes = list(model.classes_)
            for image_id, expected, probabilities in zip(train.loc[take, 'image_id'], y[take], scores):
                actual = probabilities[classes.index(expected)]
                wrong = max(p for c, p in zip(classes, probabilities) if c != expected)
                records.append({'image_id': image_id, 'expected_label': expected,
                                'head_label': str(classes[int(np.argmax(probabilities))]),
                                'class_scores': dict(zip(map(str, classes), map(float, probabilities))),
                                'wrong_class_margin': float(wrong - actual),
                                'seed': recipe['seed'], 'outer_fold': int(fold), 'roi_domain': 'full_image'})
            print(f'[gallery] completed outer fold {fold}', flush=True)
    predictions = pd.DataFrame(records)
    predictions.to_json(destination / 'training_oof_predictions.jsonl', orient='records', lines=True)
    gallery = select_gallery(predictions, memberships)
    gallery.drop(columns=['class_scores']).to_csv(destination / 'gallery.csv', index=False)
    base = Path(cfg['root']) / cfg['datasets']['sources'][source]['dir']
    cards = []
    for row in gallery.itertuples():
        uri = local_image_url(base / row.relative_path, destination)
        cards.append(f'<figure><img width="240" src="{html.escape(uri, quote=True)}"><figcaption>'
                     f'{html.escape(row.canonical_label)} / {html.escape(row.category)}<br>'
                     f'{html.escape(row.group_id)}; head: {html.escape(row.head_label)}; '
                     f'wrong-class margin {row.wrong_class_margin:.4f}</figcaption></figure>')
    (destination / 'gallery.html').write_text('<!doctype html><meta charset="utf-8"><title>TRAIN OOF review</title>'
        '<h1>Training-only out-of-fold baseline review</h1><p>Folder labels are unadjudicated. '
        'Head scores are research scores. No relabeling is implied. Local image references only.</p>' + ''.join(cards), encoding='utf-8')
    save_review_queue(memberships, manifest, base, destination)
    return destination


def save_review_queue(memberships, manifest, base, destination):
    queue = build_review_queue(memberships, manifest)
    queue.to_csv(destination / 'reliability_label_review.csv', index=False)
    review_cards = []
    for row in queue.itertuples():
        pictures = ''.join(f'<img loading="lazy" width="180" src="{html.escape(local_image_url(base / path, destination), quote=True)}">'
                           for path in row.relative_paths.split('|'))
        review_cards.append(f'<details><summary>{html.escape(row.group_id)}: {row.images} images; '
                            f'{row.unique_exact_hashes} exact hashes; qualified review pending</summary>{pictures}</details>')
    (destination / 'telogen_review.html').write_text('<!doctype html><meta charset="utf-8"><title>Telogen review queue</title>'
        '<h1>All training telogen-effluvium copy groups</h1><p>Original folder labels are not clinical adjudication. '
        'Record duplicate grouping, suitability, ambiguity, reviewer and reasons in reliability_label_review.csv. '
        'Do not relabel from model predictions.</p>' + ''.join(review_cards), encoding='utf-8')
    return destination
