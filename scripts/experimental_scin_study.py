"""Source-specific SCIN experiment; never certifies scalp labels or promotes models.

Acquire one image per source case, audit connected copies against the primary
corpus, then develop a negative-only research policy before opening holdout pixels.
Head/neck is a proxy domain, not confirmed scalp. Mechanical crops are stress
probes, not qualified lesion annotations. Original release gates remain unchanged.
"""

from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import json
import math
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scalptrack.config import load_config  # noqa: E402
from scalptrack.decision_policy import POLICY_VERSION, decide, legacy_policy  # noqa: E402
from scalptrack.io_utils import array_sha256, validate_roi  # noqa: E402
from scalptrack.reliability_metrics import bootstrap_intervals, group_weights, metrics, ratio  # noqa: E402
from scalptrack.reliability_policy import threshold_curve  # noqa: E402

SOURCE = 'https://github.com/google-research-datasets/scin'
BUCKET = 'https://storage.googleapis.com/dx-scin-public-data/'
MAPPING = {'Folliculitis': 'folliculitis', 'Psoriasis': 'psoriasis',
           'Seborrheic Dermatitis': 'seborrheic_dermatitis',
           'Allergic Contact Dermatitis': 'contact_dermatitis',
           'Irritant Contact Dermatitis': 'contact_dermatitis',
           'CD - Contact dermatitis': 'contact_dermatitis',
           'Contact dermatitis, NOS': 'contact_dermatitis'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def select_cases(cases, labels, negative_limit=200):
    rows = cases.merge(labels[['case_id', 'weighted_skin_condition_label']], on='case_id', validate='one_to_one')
    selected = []
    for row in rows.to_dict('records'):
        weights = ast.literal_eval(row['weighted_skin_condition_label']) if pd.notna(row['weighted_skin_condition_label']) else {}
        if weights:
            top = max(weights, key=lambda key: (weights[key], key))
            unique = sum(value == weights[top] for value in weights.values()) == 1
        else:
            top, unique = None, False
        head = row.get('body_parts_head_or_neck') == 'YES'
        limb = row.get('body_parts_arm') == 'YES' or row.get('body_parts_leg') == 'YES'
        sensitive = any(row.get(key) == 'YES' for key in ('body_parts_genitalia_or_groin', 'body_parts_buttocks'))
        mapped = MAPPING.get(top) if unique and weights[top] >= .6 and head else None
        if mapped is None and (head or not limb or sensitive):
            continue
        image = row.get('image_1_path')
        if not isinstance(image, str) or not image.startswith('dataset/images/') or '..' in Path(image).parts:
            continue
        selected.append({'case_id': str(row['case_id']), 'object_path': image,
                         'relative_path': f"images/{Path(image).name}", 'mapped_label': mapped,
                         'negative_kind': None if mapped else 'non_scalp',
                         'source_label': top, 'source_label_weight': weights.get(top),
                         'evidence_scope': 'head_neck_proxy_not_confirmed_scalp' if mapped else 'self_reported_limb_site',
                         'source': 'scin', 'source_version': str(row['release'])})
    frame = pd.DataFrame(selected)
    if frame.empty:
        raise ValueError('No eligible source cases')
    frame['selection_order'] = frame.case_id.map(lambda value: hashlib.sha256(f'scin-study-v1:{value}'.encode()).hexdigest())
    positives = frame[frame.mapped_label.notna()]
    negatives = frame[frame.mapped_label.isna()].sort_values('selection_order').head(negative_limit)
    return pd.concat([positives, negatives]).sort_values('case_id').drop(columns='selection_order').reset_index(drop=True)


def acquire(root, destination):
    destination.mkdir(parents=True, exist_ok=False)
    root.mkdir(parents=True, exist_ok=True)
    metadata_urls = {
        'LICENSE': 'https://raw.githubusercontent.com/google-research-datasets/scin/main/LICENSE',
        'dataset_schema.md': 'https://raw.githubusercontent.com/google-research-datasets/scin/main/dataset_schema.md',
        'scin_cases.csv': BUCKET + 'dataset/scin_cases.csv',
        'scin_labels.csv': BUCKET + 'dataset/scin_labels.csv',
    }
    for name, url in metadata_urls.items():
        if not (root / name).exists():
            with urllib.request.urlopen(url, timeout=60) as response:
                data = response.read(15_000_001)
            if len(data) > 15_000_000:
                raise ValueError('Source metadata exceeds 15 MB bound')
            (root / name).write_bytes(data)
    cases = pd.read_csv(root / 'scin_cases.csv', dtype={'case_id': str})
    labels = pd.read_csv(root / 'scin_labels.csv', dtype={'case_id': str})
    selected = select_cases(cases, labels)
    selected.to_csv(destination / 'selected_cases.csv', index=False)
    write_json(destination / 'protocol.json', {
        'schema': 'scin-experimental-source-study.v1', 'source': SOURCE, 'license': 'SCIN Data Use License',
        'source_metadata_sha256': {name: sha(root / name) for name in ('scin_cases.csv', 'scin_labels.csv', 'LICENSE')},
        'script_sha256': sha(__file__), 'mapping': MAPPING, 'minimum_top_label_weight': .6,
        'selection': 'all unique-top mapped head/neck cases; 200 SHA-ordered limb-site cases; first image only',
        'roles': 'connected source-case/copy components assigned by ingestion before any model scoring',
        'families': ['legacy_match', 'head_probability_uncalibrated'],
        'class_constraints': {'precision_min': .8, 'fpr_max': .1, 'accepted_groups_min': 5},
        'ood': 'development-only non-scalp false reports <=0.1; maximize positive retention; no healthy validation',
        'family_selection': 'mean supported-class recall, selective accuracy, head_probability_uncalibrated',
        'crop': 'central 75 percent of decoded image; mechanical stress only; same source case/role',
        'confirmation': 'one-use source-case holdout after policy freeze; not clinical/release confirmation',
        'bootstrap': {'replicates': 2000, 'seed': 42}, 'promoted': False,
        'missing': ['qualified primary-label review', 'confirmed scalp anatomy', 'healthy scalp negatives',
                    'qualified ROI annotations', 'verified subject identity across cases', 'all-ten-class support']})
    (root / 'images').mkdir(exist_ok=True)

    def fetch(row):
        path = root / row['relative_path']
        try:
            if not path.exists():
                with urllib.request.urlopen(BUCKET + row['object_path'], timeout=60) as response:
                    data = response.read(25_000_001)
                if len(data) > 25_000_000:
                    raise ValueError('Image exceeds 25 MB download bound')
                temporary = path.with_suffix('.download')
                temporary.write_bytes(data)
                temporary.replace(path)
            return {**row, 'download_status': 'ok', 'source_sha256': sha(path), 'download_error': None}
        except Exception as exc:
            return {**row, 'download_status': 'failed', 'source_sha256': None, 'download_error': str(exc)}
    with ThreadPoolExecutor(max_workers=4) as executor:
        records = list(executor.map(fetch, selected.to_dict('records')))
    pd.DataFrame(records).to_csv(destination / 'downloads.csv', index=False)
    print(f"Downloaded {sum(row['download_status'] == 'ok' for row in records)}/{len(records)} source cases", flush=True)


def audit(root, acquisition, destination):
    from ingest_external_dataset import assign_external_roles, build_external_manifest

    destination.mkdir(parents=True, exist_ok=False)
    selected = pd.read_csv(acquisition / 'downloads.csv', dtype={'case_id': str})
    selected = selected[selected.download_status.eq('ok')]
    manifest = build_external_manifest(root / 'images', 'scin', source_url=SOURCE,
                                      license_name='SCIN Data Use License', version='1.0.0')
    manifest['relative_path'] = 'images/' + manifest.relative_path
    manifest = manifest[manifest.relative_path.isin(selected.relative_path)].copy()
    manifest['mapped_label'] = manifest.relative_path.map(selected.set_index('relative_path').mapped_label)
    selected = selected.set_index('relative_path')
    metadata = pd.DataFrame({'relative_path': manifest.relative_path})
    metadata['case_id'] = metadata.relative_path.map(selected.case_id).map(lambda value: f'scin:{value}')
    metadata['source_group'] = metadata.case_id
    metadata['negative_kind'] = metadata.relative_path.map(selected.negative_kind)
    metadata['annotation_provenance'] = 'SCIN published dermatologist differential; anatomy self-report; no local clinical review'
    cfg = load_config()
    primary = cfg['datasets']['primary']
    existing = pd.read_csv(ROOT / cfg['paths']['manifests'] / f'{primary}_manifest.csv')
    audited = assign_external_roles(manifest, root, metadata=metadata, existing=existing,
                                   existing_root=ROOT / cfg['datasets']['sources'][primary]['dir'],
                                   supported_classes=sorted(set(MAPPING.values())))
    for field in ('source_label', 'source_label_weight', 'evidence_scope'):
        audited[field] = audited.relative_path.map(selected[field])
    # These are source case IDs, not verified distinct patients. No qualified flags are manufactured.
    audited.to_csv(destination / 'inventory.csv', index=False)
    for role in ('external_development', 'sealed_confirmation', 'quarantined_existing_overlap'):
        audited[audited.acquisition_role.eq(role)].to_csv(destination / f'{role}.csv', index=False)
    write_json(destination / 'audit_summary.json', {
        'source': SOURCE, 'inventory_sha256': sha(destination / 'inventory.csv'),
        'roles': audited.groupby('acquisition_role').size().to_dict(),
        'cases_not_verified_patients': int(audited.case_id.nunique()),
        'qualified_scalp_cases': 0, 'qualified_roi_cases': 0, 'healthy_scalp_cases': 0,
        'primary_reference_images': len(existing), 'copy_check': 'exact_and_dihedral_near_copy_thumbnail_ORB_all_primary_images',
        'promoted': False})
    print('Connected case/copy roles frozen before model scoring', flush=True)


def central_roi(rgb):
    height, width = rgb.shape[:2]
    x0, y0 = width // 8, height // 8
    roi = (x0, y0, width - x0, height - y0)
    validate_roi(rgb.shape, roi)
    return roi, rgb[roi[1]:roi[3], roi[0]:roi[2]].copy()


def score(rows, root, resources, *, crop=False):
    from app.engine import decode_upload

    records, images = [], []
    for row in rows.to_dict('records'):
        item = {**row, 'expected_label': row.get('mapped_label'), 'role': row['acquisition_role'],
                'roi_domain': 'roi' if crop else 'full_image', 'eligible': False,
                'crop_provenance': 'mechanical_center_75pct_not_qualified_ROI' if crop else None}
        try:
            path = root / row['relative_path']
            if sha(path) != row['file_hash']:
                raise ValueError('Image content differs from frozen inventory')
            rgb = decode_upload(path.read_bytes())
            roi, pixels = central_roi(rgb) if crop else ((0, 0, rgb.shape[1], rgb.shape[0]), rgb)
            item.update(effective_roi_xyxy=list(roi), roi_sha256=array_sha256(pixels),
                        eligible=min(pixels.shape[:2]) >= 128)
            if item['eligible']:
                images.append((len(records), pixels))
            else:
                item['input_error'] = 'crop_below_128_pixels'
        except Exception as exc:
            item['input_error'] = str(exc)
        records.append(item)
    model, scorer = resources.bundle['model'], resources.bundle['match_scorer']
    for start in range(0, len(images), 16):
        batch = images[start:start + 16]
        embedding = resources.backbone.embed([pixels for _, pixels in batch])
        heads, matches, similarity = model.predict_proba(embedding), scorer(embedding), scorer.nearest_similarity(embedding)
        for offset, (index, _) in enumerate(batch):
            records[index].update(similarity=float(similarity[offset]),
                head_probability_uncalibrated=dict(zip(map(str, model.classes_), map(float, heads[offset]))),
                legacy_match=dict(zip(map(str, scorer.match_classes), map(float, matches[offset]))))
    return pd.DataFrame(records)


def decisions(rows, policy, family):
    output = rows.copy()
    values = [decide(row.get(family, {}), {'similarity': row.get('similarity')},
                     {'eligible': bool(row['eligible']), 'domain': 'full_image'}, policy)
              for row in rows.to_dict('records')]
    # Crop policies are stress-tested only; these do not become public ROI predictions.
    for field in ('verdict', 'reported_label', 'predicted_label', 'accepted_labels', 'threshold_accepted_labels', 'top_score'):
        output[field] = [value[field] for value in values]
    return output


def develop(rows, classes, family):
    if set(rows.acquisition_role) != {'external_development'}:
        raise ValueError('Only development roles can select experimental thresholds')
    valid = rows[rows.eligible].copy()
    if valid.empty or not valid.expected_label.isin(classes).any() or not valid.negative_kind.eq('non_scalp').any():
        raise ValueError('Development requires usable positive proxies and non-scalp negatives')
    valid['scores'] = valid[family]
    policy = {'version': POLICY_VERSION, 'score_type': family, 'research_only': True,
              'healthy_reporting': False, 'classes': {label: threshold_curve(valid, label) for label in classes},
              'domains': {'full_image': {'supported': True, 'ood_threshold': -1.}},
              'evidence_scope': 'SCIN_head_neck_proxy_and_limb_negatives_only_no_clinical_or_ROI_validation'}
    curves, weights = [], group_weights(valid.group_id)
    positive = valid.expected_label.isin(classes).to_numpy()
    for cutoff in sorted(set(valid.similarity)) + [float(np.nextafter(valid.similarity.max(), np.inf))]:
        candidate = copy.deepcopy(policy)
        candidate['domains']['full_image']['ood_threshold'] = float(cutoff)
        predictions = decisions(valid, candidate, family)
        reported = predictions.reported_label.notna().to_numpy()
        fpr = ratio(weights[~positive & reported].sum(), weights[~positive].sum())
        retained = ratio(weights[positive & valid.similarity.ge(cutoff).to_numpy()].sum(), weights[positive].sum())
        curves.append({'cutoff': float(cutoff), 'non_scalp_false_report_rate': fpr,
                       'positive_proxy_retention': retained, 'feasible': fpr <= .1})
    best = max((point for point in curves if point['feasible']),
               key=lambda point: (point['positive_proxy_retention'], -point['non_scalp_false_report_rate'], point['cutoff']))
    policy['domains']['full_image']['ood_threshold'] = best['cutoff']
    predictions = decisions(rows, policy, family)
    summary = metrics(predictions, classes, weighting='equal_group', include_curve=False)
    supported = [label for label in classes if summary['per_class'][label]['positive_groups']]
    key = [float(np.mean([summary['per_class'][label]['recall'] for label in supported])),
           summary['selective_accuracy'] if summary['selective_accuracy'] is not None else -1,
           family == 'head_probability_uncalibrated']
    return {'policy': policy, 'ood_curve': curves, 'metrics': summary, 'selection_key': key}


def claim_holdout(rows, registry):
    registry.mkdir(parents=True, exist_ok=True)
    keys = sorted({f'content_{value}' for value in rows.file_hash} |
                  {f'case_{hashlib.sha256(str(value).encode()).hexdigest()}' for value in rows.case_id})
    if any((registry / f'{key}.json').exists() for key in keys):
        raise ValueError('Holdout case/content already consumed; new data required')
    # Exclusive claims survive partial failures and interrupted evaluation.
    for key in keys:
        with (registry / f'{key}.json').open('x', encoding='utf-8') as stream:
            json.dump({'schema': 'experimental_scin_claim.v1', 'key': key}, stream)


def negative_group_interval(predicted):
    """Wilson supplement avoids a zero-width bootstrap interval after zero events."""
    negative = predicted[predicted.negative_kind.eq('non_scalp')]
    events = negative.groupby('group_id').reported_label.agg(lambda values: values.notna().any())
    n = len(events)
    if not n:
        return {'groups': 0, 'reported_groups': 0, 'lower': None, 'upper': None}
    count = int(events.sum())
    rate, z = count / n, 1.959963984540054
    denominator = 1 + z * z / n
    centre = (rate + z * z / (2 * n)) / denominator
    radius = z * math.sqrt(rate * (1 - rate) / n + z * z / (4 * n * n)) / denominator
    return {'groups': n, 'reported_groups': count, 'rate': rate,
            'lower': max(0., centre - radius), 'upper': min(1., centre + radius),
            'assumption': 'independent_connected_case_copy_components_not_verified_patients'}


def evaluate(root, inventory, acquisition, destination):
    from app.engine import classify, decode_upload, load_resources

    rows = pd.read_csv(inventory, dtype={'case_id': str})
    rows['mapped_label'] = rows.mapped_label.where(rows.mapped_label.notna(), None)
    development = rows[rows.acquisition_role.eq('external_development')]
    holdout = rows[rows.acquisition_role.eq('sealed_confirmation')]
    if development.empty or holdout.empty or set(development.group_id) & set(holdout.group_id):
        raise ValueError('Nonempty disjoint case/copy roles required')
    if set(development.file_hash) & set(holdout.file_hash):
        raise ValueError('Image content crosses development/holdout roles')
    active_rows = pd.concat([development, holdout])
    if active_rows.groupby('group_id').mapped_label.agg(lambda values: values.fillna('__non_scalp__').nunique()).gt(1).any():
        raise ValueError('Conflicting source annotations in a copy/case component require quarantine')
    destination.mkdir(parents=True, exist_ok=False)
    resources = load_resources()
    if resources.model_error or resources.bundle['bundle_version'] != '3.0':
        raise ValueError('This preregistered experiment requires the preserved v3 baseline')
    classes = sorted(resources.bundle['classes'])
    frozen = {'inventory_sha256': sha(inventory), 'acquisition_protocol_sha256': sha(acquisition / 'protocol.json'),
              'model_sha256': resources.model_artifact_sha256, 'script_sha256': sha(__file__),
              'preprocessing': resources.preprocessing_version, 'promoted': False,
              'release_gates_evaluated': False}
    write_json(destination / 'intent.json', frozen)
    (destination / 'source_snapshot.py').write_bytes(Path(__file__).read_bytes())
    with threadpool_limits(limits=2):
        scored = score(development, root, resources)
        scored.to_json(destination / 'development_scores.jsonl', orient='records', lines=True)
        check = scored[scored.eligible].iloc[0]
        actual = classify(decode_upload((root / check.relative_path).read_bytes()), resources)
        np.testing.assert_allclose([actual['class_scores'][label] for label in classes],
                                   [check.legacy_match[label] for label in classes], atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(actual['similarity'], check.similarity, atol=1e-6)
        if actual['research_head_label'] != max(check.head_probability_uncalibrated, key=check.head_probability_uncalibrated.get):
            raise AssertionError('Experimental scores differ from the app classification path')
        write_json(destination / 'classification_equivalence.json', {
            'development_image_id': check.image_id, 'app_batch_score_equivalence': True,
            'model_sha256': resources.model_artifact_sha256, 'formal_release_attestation': False})
        families = {family: develop(scored, classes, family) for family in ('legacy_match', 'head_probability_uncalibrated')}
        winner = max(families, key=lambda family: families[family]['selection_key'])
        write_json(destination / 'frozen_policy.json', {'selected_family': winner, 'families': families, **frozen})
        frozen['policy_sha256'] = sha(destination / 'frozen_policy.json')
        # No holdout pixels or scores are opened until policies and source identities are frozen.
        claim_holdout(holdout, ROOT / 'outputs/results/reliability/scin/external_holdout_registry')
        write_json(destination / 'confirmation_claim.json', frozen)
        confirmed = score(holdout, root, resources)
        cropped = score(holdout, root, resources, crop=True)
        confirmed.to_json(destination / 'holdout_scores.jsonl', orient='records', lines=True)
        cropped.to_json(destination / 'mechanical_crop_scores.jsonl', orient='records', lines=True)
        summary = {'status': 'experimental_source_benchmark_only', 'selected_family': winner, **frozen,
                   'development_cases': int(development.case_id.nunique()), 'holdout_cases': int(holdout.case_id.nunique()),
                   'qualified_scalp_review_completed': False, 'healthy_scalp_validation_completed': False,
                   'qualified_roi_validation_completed': False, 'formal_release_confirmation_completed': False,
                   'family_reports': {}}
        for family, result in families.items():
            report = {}
            for name, data in [('full_image', confirmed), ('mechanical_crop_stress', cropped)]:
                predicted = decisions(data, result['policy'], family)
                predicted.to_json(destination / f'{family}_{name}_decisions.jsonl', orient='records', lines=True)
                report[name] = {'metrics': metrics(predicted, classes, weighting='equal_group', include_curve=False),
                                'intervals': bootstrap_intervals(predicted, classes, weighting='equal_group'),
                                'negative_group_wilson_interval': negative_group_interval(predicted),
                                'decode_or_eligibility_failures': int((~predicted.eligible).sum())}
            summary['family_reports'][family] = report
        active = legacy_policy(resources.condition_thresholds, resources.ood_threshold)
        active_predictions = decisions(confirmed, active, 'legacy_match')
        active_predictions.to_json(destination / 'active_legacy_decisions.jsonl', orient='records', lines=True)
        summary['active_legacy_comparator'] = metrics(active_predictions, classes, weighting='equal_group', include_curve=False)
        summary['active_legacy_negative_group_interval'] = negative_group_interval(active_predictions)
        summary['limitations'] = json.loads((acquisition / 'protocol.json').read_text())['missing']
        write_json(destination / 'report.json', summary)
    print(f'Completed experimental source benchmark: {destination}; promoted=False', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['acquire', 'audit', 'evaluate'])
    parser.add_argument('--root', type=Path, default=ROOT / 'data/raw/scin')
    parser.add_argument('--acquisition', type=Path, default=ROOT / 'outputs/results/reliability/scin/external_acquisition_v1')
    parser.add_argument('--audit', type=Path, default=ROOT / 'data/manifests/external_scin_experimental_v1')
    parser.add_argument('--destination', type=Path)
    args = parser.parse_args()
    if args.stage == 'acquire':
        acquire(args.root, args.destination or args.acquisition)
    elif args.stage == 'audit':
        audit(args.root, args.acquisition, args.destination or args.audit)
    else:
        evaluate(args.root, args.audit / 'inventory.csv', args.acquisition,
                 args.destination or ROOT / 'outputs/results/reliability/scin/external_evaluation_v1')


if __name__ == '__main__':
    main()
