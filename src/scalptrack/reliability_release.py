"""Frozen, one-use confirmation evaluation. Missing evidence blocks promotion."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from scalptrack.model_release import atomic_json, digest, sha
from scalptrack.reliability_metrics import bootstrap_intervals, metrics, paired_group_bootstrap

ROLES = ('fit', 'calibration', 'decision', 'historical', 'confirmation')
CONTRACT_FIELDS = ('model_content_sha256', 'preprocessing_version', 'reporting_policy', 'data_role_digests',
                   'inference_config_sha256', 'training_protocol_digest')


def frozen_contract(bundle):
    return digest({key: bundle[key] for key in CONTRACT_FIELDS})


def validate_roles(manifests):
    """Group identity must already connect copies, patients, sessions and sources."""
    if set(manifests) != set(ROLES):
        raise ValueError('All five frozen data roles are required')
    all_rows = pd.concat(list(manifests.values()), ignore_index=True)
    for field in ('patient_id', 'case_id', 'source_group'):
        if field in all_rows:
            known = all_rows[all_rows[field].notna() & all_rows[field].astype(str).str.strip().ne('')]
            if (known.groupby(field).group_id.nunique() > 1).any():
                raise ValueError(f'Known {field} identities must be connected into one group')
    seen = {key: set() for key in ('image_id', 'group_id', 'source_sha256')}
    for role in ROLES:
        rows = manifests[role]
        required = {'image_id', 'group_id', 'source_sha256'}
        if rows.empty or not required <= set(rows) or rows[list(required)].isna().any().any():
            raise ValueError(f'Nonempty {role} manifest with known IDs, groups and source hashes required')
        if role == 'calibration' and 'calibration_fold' in rows:
            if not {'role', 'calibration_fold'} <= set(rows) or rows.calibration_fold.isna().any():
                raise ValueError('Explicit calibration-fold roles required')
            fitting = manifests['fit'].set_index('image_id')
            for _, fold in rows.groupby('calibration_fold'):
                if (fold.image_id.duplicated().any() or set(fold.image_id) != set(fitting.index)
                        or set(fold.role) != {'estimator_fit', 'sigmoid_fit'}
                        or (fold.groupby('group_id').role.nunique() != 1).any()):
                    raise ValueError('Calibration-fold leakage or incomplete TRAIN membership')
                aligned = fitting.loc[fold.image_id]
                if (list(aligned.group_id) != list(fold.group_id)
                        or list(aligned.source_sha256) != list(fold.source_sha256)):
                    raise ValueError('Calibration-fold identity differs from TRAIN')
            held = rows[rows.role == 'sigmoid_fit']
            if (rows.calibration_fold.nunique() < 3 or held.image_id.duplicated().any()
                    or set(held.image_id) != set(fitting.index)):
                raise ValueError('Calibration must hold out every TRAIN image exactly once in at least three folds')
            continue  # TRAIN CV reuses fit membership only across explicitly disjoint folds.
        if rows.image_id.duplicated().any():
            raise ValueError(f'Duplicate image IDs in {role}')
        for key in required:
            values = set(rows[key])
            if values & seen[key]:
                raise ValueError(f'Cross-role {key} leakage in {role}')
            seen[key].update(values)
        if role in ('historical', 'confirmation'):
            required = {'relative_path', 'expected_label', 'roi_domain', 'source', 'negative_kind', 'qualified_review'}
            if not required <= set(rows) or not rows.roi_domain.isin(['full_image', 'roi']).all():
                raise ValueError(f'Incomplete {role} evaluation provenance')
            if rows.source.isna().any() or rows.source.astype(str).str.strip().eq('').any():
                raise ValueError('Evaluation source required')
            if role == 'confirmation' and not rows.qualified_review.eq(True).all():
                raise ValueError('Confirmation requires qualified review')
            if not rows.negative_kind.astype(object).fillna('condition').isin(['condition', 'healthy', 'unsupported_condition', 'non_scalp']).all():
                raise ValueError('Unknown negative kind')
            if rows.roi_domain.eq('roi').any() and 'bbox_xyxy' not in rows:
                raise ValueError('ROI records require native coordinate boxes')


def claim_evaluation(registry, identity, kind, *, confirmation_groups=(), confirmation_hashes=()):
    """An exclusive directory lock prevents concurrent/repeated sealed evaluations.

    Confirmation groups/content can never be reused by another candidate, even
    with a renamed manifest. Failed/interrupted claims remain consumed.
    """
    registry = Path(registry)
    registry.mkdir(parents=True, exist_ok=True)
    lock = registry / '.claim-lock'
    lock.mkdir()  # fail closed if another evaluator is claiming data
    try:
        groups, hashes = set(confirmation_groups), set(confirmation_hashes)
        for path in registry.glob('*.json'):
            previous = json.loads(path.read_text(encoding='utf-8'))
            if previous['kind'] == kind and previous['identity'] == identity:
                raise ValueError(f'{kind} evaluation already consumed; never rerun sealed evidence')
            if kind == 'confirmation' and previous['kind'] == kind:
                if groups & set(previous['groups']) or hashes & set(previous['source_hashes']):
                    raise ValueError('Confirmation groups/content already consumed; acquire new data')
        atomic_json(registry / f'{digest([kind, identity])}.json', {
            'identity': identity, 'kind': kind, 'groups': sorted(groups), 'source_hashes': sorted(hashes)})
    finally:
        lock.rmdir()


def summarize(rows, classes, *, replicates=2000):
    if rows.empty:
        return {'status': 'unmeasurable', 'reason': 'no_independent_support'}
    return {weighting: {'metrics': metrics(rows, classes, weighting=weighting, include_curve=False),
                        'intervals': bootstrap_intervals(rows, classes, weighting=weighting, replicates=replicates)}
            for weighting in ('image', 'equal_group')}


def confirmation_report(candidate, baseline, bundle, *, replicates=2000):
    """Apply fixed GATE-004..007. No threshold/model selection occurs here."""
    classes = bundle['classes']
    if candidate.empty:
        return {'gates': {f'GATE-00{i}': {'status': 'unmeasurable', 'reason': 'no_confirmation_data'}
                          for i in range(4, 8)}, 'slices': {}}
    supported = candidate.expected_label.isin(classes)
    negative = ~supported
    slices = {domain: summarize(candidate[candidate.roi_domain == domain], classes, replicates=replicates)
              for domain in ('full_image', 'roi')}
    for kind in ('healthy', 'unsupported_condition', 'non_scalp'):
        slices[kind] = summarize(candidate[negative & candidate.negative_kind.eq(kind)], classes, replicates=replicates)
    sources = {str(source): summarize(rows, classes, replicates=replicates)
               for source, rows in candidate[negative].groupby('source')}
    class_checks, coverages = {}, {}
    for domain, policy in bundle['reporting_policy']['domain_policies'].items():
        if not policy['domains'][domain]['supported']:
            class_checks[domain] = {'status': 'unsupported_domain', 'classes': {}}
            continue
        summary = slices[domain]
        checks = {}
        for label, spec in policy['classes'].items():
            if not spec['enabled']:
                checks[label] = {'status': 'disabled'}
                continue
            if 'equal_group' not in summary:
                checks[label] = {'status': 'unmeasurable'}
                continue
            values = summary['equal_group']['metrics']['per_class'][label]
            interval = summary['equal_group']['intervals'][f'{label}.precision']
            passed = (values['positive_groups'] >= 20 and values['accepted_groups'] >= 20
                      and values['precision'] is not None and values['precision'] >= .80
                      and values['fpr'] is not None and values['fpr'] <= .10
                      and interval['lower'] is not None and interval['lower'] >= .65)
            checks[label] = {'status': 'passed' if passed else 'failed', **values, 'precision_interval': interval}
        class_checks[domain] = {'classes': checks}
        part = candidate[(candidate.roi_domain == domain) & supported]
        coverages[domain] = summarize(part, classes, replicates=replicates)
    enabled = [v for domain in class_checks.values() for v in domain['classes'].values() if v['status'] != 'disabled']
    gates = {'GATE-004': {'status': 'passed' if enabled and all(v['status'] == 'passed' for v in enabled) else 'failed',
                          'domains': class_checks}}
    negatives = candidate[negative]
    negative_summary = summarize(negatives, classes, replicates=replicates)
    kinds = set(negatives.negative_kind.dropna())
    negative_rate = (negative_summary['equal_group']['metrics']['any_condition_false_report_rate']
                     if 'equal_group' in negative_summary else None)
    gates['GATE-005'] = {'status': ('unmeasurable' if not {'healthy', 'unsupported_condition', 'non_scalp'} <= kinds else
                                   'passed' if negative_rate is not None and negative_rate <= .10 else 'failed'),
                         'negative_summary': negative_summary, 'by_source': sources}
    overall = summarize(candidate[supported], classes, replicates=replicates)
    coverage = overall.get('equal_group', {}).get('metrics', {}).get('coverage')
    gates['GATE-006'] = {'status': 'passed' if coverage is not None and coverage >= .30 else 'failed',
                         'supported_conditions': overall, 'by_domain': coverages}
    if baseline is None or baseline.empty:
        gates['GATE-007'] = {'status': 'unmeasurable', 'reason': 'matched_baseline_missing'}
    else:
        left = baseline[baseline.expected_label.isin(classes)]
        right = candidate[supported]
        statistic = lambda r: metrics(r, classes, weighting='equal_group', prediction='head_label', include_curve=False)['macro_f1']
        a, b = statistic(left), statistic(right)
        interval = paired_group_bootstrap(left, right, statistic, replicates=replicates)
        difference = None if a is None or b is None else b - a
        status = ('inconclusive' if interval['lower'] is None or difference is None else
                  'passed' if difference >= -.02 and interval['lower'] >= -.02 else
                  'failed' if interval['upper'] < -.02 else 'inconclusive')
        gates['GATE-007'] = {'status': status, 'difference': difference, 'paired_interval': interval,
                             'metric': 'equal_group_head_argmax_macro_f1'}
    return {'gates': gates, 'slices': slices}


def score_manifest(rows, image_root, resources, engine, destination):
    """The actual app decode/ROI/analysis path, including failed inputs in denominators."""
    from scalptrack.io_utils import load_image, map_roi
    records = []
    base = Path(image_root).resolve()
    with Path(destination).open('x', encoding='utf-8') as output:
        for row in rows.itertuples():
            record = {key: getattr(row, key) for key in
                      ('image_id', 'group_id', 'expected_label', 'roi_domain', 'source', 'negative_kind')}
            record = {key: None if pd.isna(value) else value for key, value in record.items()}
            record.update(reported_label=None, head_label=None, accepted_labels=[], verdict='unavailable')
            try:
                path = (base / row.relative_path).resolve()
                if not path.is_relative_to(base) or sha(path) != row.source_sha256:
                    raise ValueError('Evaluation image path/content mismatch')
                data = path.read_bytes()
                native_shape = load_image(path).rgb.shape
                rgb = engine.decode_upload(data)
                bbox = getattr(row, 'bbox_xyxy', None)
                roi = tuple(json.loads(bbox)) if isinstance(bbox, str) and bbox else None
                if row.roi_domain == 'roi' and roi is None:
                    raise ValueError('ROI requires native box')
                transform = map_roi(native_shape, rgb.shape, roi)
                effective = transform['normalized_roi_xyxy']
                domain = 'full_image' if effective == [0, 0, rgb.shape[1], rgb.shape[0]] else 'roi'
                if domain != row.roi_domain:
                    raise ValueError('Declared/effective ROI domain mismatch')
                result = engine.analyze(rgb, resources, roi=tuple(effective), coordinate_transform=transform,
                                        image_id=str(row.image_id))['result']['classification']
                record.update(reported_label=result['reported_label'], head_label=result.get('research_head_label'),
                              accepted_labels=result['accepted_labels'], verdict=result['verdict'],
                              rejection_reason=result.get('rejection_reason'), classification=result)
            except Exception as exc:
                record['error'] = f'{type(exc).__name__}: {exc}'
            records.append(record)
            output.write(json.dumps(record, default=str, allow_nan=False) + '\n')
            output.flush()
    return pd.DataFrame(records)
