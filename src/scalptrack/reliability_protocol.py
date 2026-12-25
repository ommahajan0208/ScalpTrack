"""Freeze existing memberships and generate fully checked training-only nested folds."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


class UnsupportedExperiment(ValueError):
    pass


def checked_folds(rows, requested, seed):
    """Stratify connected groups, checking every class on both sides of every boundary."""
    groups = rows[['group_id', 'canonical_label']].drop_duplicates().sort_values('group_id')
    if groups.group_id.duplicated().any():
        from sklearn.model_selection import StratifiedGroupKFold
        minimum = int(groups.groupby('canonical_label').size().min())
        classes = set(rows.canonical_label)
        # One row per group/label prevents copied variants from driving stratification.
        for count in range(min(requested, minimum), 2, -1):
            splitter = StratifiedGroupKFold(n_splits=count, shuffle=True, random_state=seed)
            assignment = {}
            for fold, (_, held) in enumerate(splitter.split(groups, groups.canonical_label, groups.group_id)):
                assignment.update({g: fold for g in groups.iloc[held].group_id})
            folds = rows.group_id.map(assignment).to_numpy()
            if all(set(rows.iloc[folds == f].canonical_label) == classes and
                   set(rows.iloc[folds != f].canonical_label) == classes for f in range(count)):
                return folds, count
        raise UnsupportedExperiment('Mixed-label connected groups cannot form three fully supported folds')
    minimum = int(groups.groupby('canonical_label').size().min())
    count = min(requested, minimum)
    if count < 3:
        raise UnsupportedExperiment(f'At least three independent groups per class required; minimum={minimum}')
    rng, assignment = np.random.default_rng(seed), {}
    for _, part in groups.groupby('canonical_label', sort=True):
        ids = rng.permutation(part.group_id.to_numpy())
        assignment.update({g: i % count for i, g in enumerate(ids)})
    folds = rows.group_id.map(assignment).to_numpy()
    classes = set(rows.canonical_label)
    for fold in range(count):
        train, held = rows.iloc[folds != fold], rows.iloc[folds == fold]
        if set(train.canonical_label) != classes or set(held.canonical_label) != classes:
            raise UnsupportedExperiment('Every fitting and evaluation fold must contain every class')
        if set(train.group_id) & set(held.group_id):
            raise ValueError('Group leakage')
    return folds, count


def connected_groups(rows):
    """Conservatively join known copy, patient, case and source-group links transitively."""
    rows = rows.copy().reset_index(drop=True)
    parent = list(range(len(rows)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for col in ('copy_group_v2', 'patient_id', 'case_id', 'source_group', 'parent_image_id'):
        if col not in rows:
            continue
        first = {}
        for i, value in enumerate(rows[col]):
            if pd.isna(value) or str(value).strip() == '':
                continue
            # patient/case/source identifiers are namespaced by dataset source.
            source = rows.iloc[i].get('dataset_source', '')
            if pd.isna(source):
                source = ''
            key = (source, str(value))
            if key in first:
                parent[find(i)] = find(first[key])
            else:
                first[key] = i
    image_indices = {str(value): i for i, value in enumerate(rows.image_id)}
    if 'parent_image_id' in rows:
        for i, value in enumerate(rows.parent_image_id):
            if pd.notna(value) and str(value).strip():
                if str(value) not in image_indices:
                    raise ValueError('Linked parent is missing from the membership inventory')
                parent[find(i)] = find(image_indices[str(value)])
    members = {}
    for i in range(len(rows)):
        members.setdefault(find(i), []).append(str(rows.iloc[i].image_id))
    names = {k: 'connected_' + hashlib.sha256('\n'.join(sorted(v)).encode()).hexdigest()[:20]
             for k, v in members.items()}
    rows['group_id'] = [names[find(i)] for i in range(len(rows))]
    if (rows.groupby('group_id').split_v2.nunique() > 1).any():
        raise ValueError('Known identity/copy group crosses existing split boundaries')
    return rows


def freeze_protocol(split_path: Path, protocol_path: Path, destination: Path, metadata=None):
    raw, protocol_raw = split_path.read_bytes(), protocol_path.read_bytes()
    protocol = yaml.safe_load(protocol_raw)
    rows = pd.read_csv(split_path)
    if rows.image_id.isna().any() or rows.image_id.duplicated().any() or rows.copy_group_v2.isna().any():
        raise ValueError('Unique image IDs and nonmissing copy groups required')
    if not set(rows.split_v2) <= {'train', 'validation', 'test'}:
        raise ValueError('Unknown split membership')
    if metadata is not None:
        extra = [c for c in ('patient_id', 'case_id', 'source_group', 'parent_image_id', 'dataset_source') if c in metadata]
        rows = rows.merge(metadata[['image_id', *extra]], on='image_id', validate='one_to_one', how='left')
    rows = connected_groups(rows).sort_values('image_id').reset_index(drop=True)
    train = rows[rows.split_v2 == 'train'].reset_index(drop=True)
    if set(train.canonical_label) != set(rows.canonical_label):
        raise UnsupportedExperiment('Every supported class requires training groups')
    records, counts = [], []
    # Compute/check ALL outer and inner folds before creating any experiment artifacts or fitting.
    for seed in protocol['seeds']:
        outer, n_outer = checked_folds(train, protocol['outer_folds'], seed)
        for fold in range(n_outer):
            fitting = train.iloc[outer != fold].reset_index(drop=True)
            inner, n_inner = checked_folds(fitting, protocol['inner_folds'], seed + fold)
            counts.append({'seed': seed, 'outer_fold': fold, 'outer_folds': n_outer, 'inner_folds': n_inner})
            inner_ids = dict(zip(fitting.image_id, map(int, inner)))
            for i, row in train.iterrows():
                records.append({'seed': seed, 'outer_fold': fold, 'image_id': row.image_id,
                                'group_id': row.group_id, 'canonical_label': row.canonical_label,
                                'role': 'outer_evaluation' if outer[i] == fold else 'outer_fit',
                                'inner_fold': inner_ids.get(row.image_id)})
    frozen = pd.DataFrame(records)
    identities = {'protocol_sha256': hashlib.sha256(protocol_raw).hexdigest(),
                  'split_sha256': hashlib.sha256(raw).hexdigest(),
                  'membership_sha256': hashlib.sha256(rows.sort_values('image_id').to_csv(index=False).encode()).hexdigest(),
                  'folds_sha256': hashlib.sha256(frozen.to_csv(index=False).encode()).hexdigest(),
                  'fold_counts': counts, 'patient_identity': 'unknown_unless_explicitly_supplied',
                  'historical_test': 'already_exposed_frozen_regression_only'}
    identities['protocol_digest'] = hashlib.sha256(json.dumps(identities, sort_keys=True).encode()).hexdigest()
    destination.mkdir(parents=True, exist_ok=False)
    (destination / 'protocol.yaml').write_bytes(protocol_raw)
    (destination / 'original_splits.csv').write_bytes(raw)
    rows.to_csv(destination / 'memberships.csv', index=False)
    frozen.to_csv(destination / 'folds.csv', index=False)
    (destination / 'protocol.json').write_text(json.dumps(identities, indent=2) + '\n', encoding='utf-8')
    return identities


def load_frozen(directory):
    """Verify immutable inputs before any fitting or evaluation."""
    identity = json.loads((directory / 'protocol.json').read_text())
    digest = identity.pop('protocol_digest')
    if hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest() != digest:
        raise ValueError('Invalid protocol identity digest')
    identity['protocol_digest'] = digest
    for filename, field in [('protocol.yaml', 'protocol_sha256'), ('original_splits.csv', 'split_sha256'),
                            ('memberships.csv', 'membership_sha256'), ('folds.csv', 'folds_sha256')]:
        if hashlib.sha256((directory / filename).read_bytes()).hexdigest() != identity[field]:
            raise ValueError(f'Frozen protocol artifact changed: {filename}')
    return identity, yaml.safe_load((directory / 'protocol.yaml').read_text())
