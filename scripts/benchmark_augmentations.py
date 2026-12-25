"""Frozen-model augmentation robustness on exposed evaluation data; no fitting."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from importlib.metadata import version
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from experimental_scin_study import negative_group_interval, sha
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.engine import decode_upload, load_resources  # noqa: E402
from scalptrack.decision_policy import decide, legacy_policy  # noqa: E402
from scalptrack.io_utils import array_sha256  # noqa: E402
from scalptrack.model_release import digest  # noqa: E402
from scalptrack.reliability_metrics import metrics  # noqa: E402
from scalptrack.reliability_protocol import load_frozen  # noqa: E402

TRANSFORMS = (
    'original', 'horizontal_flip', 'rotate_minus_10', 'rotate_plus_10',
    'brightness_090', 'brightness_110', 'contrast_090', 'contrast_110',
    'gaussian_blur_sigma_1', 'gaussian_noise_sigma_5', 'center_crop_90', 'center_crop_75',
)
DESCRIPTIONS = {
    'original': 'Identity; decoded pixels unchanged',
    'horizontal_flip': 'Horizontal reflection',
    'rotate_minus_10': '-10 degrees; bilinear interpolation; reflected borders; fixed dimensions',
    'rotate_plus_10': '+10 degrees; bilinear interpolation; reflected borders; fixed dimensions',
    'brightness_090': 'Multiply RGB intensity by 0.9; round and clip to uint8',
    'brightness_110': 'Multiply RGB intensity by 1.1; round and clip to uint8',
    'contrast_090': 'Scale deviations from global RGB mean by 0.9',
    'contrast_110': 'Scale deviations from global RGB mean by 1.1',
    'gaussian_blur_sigma_1': '5x5 Gaussian blur; sigma=1 decoded pixel; reflected borders',
    'gaussian_noise_sigma_5': 'Gaussian noise sigma=5 intensity units; seed from case ID and seed 42',
    'center_crop_90': 'Remove floor(5% of width/height) from each edge',
    'center_crop_75': 'Remove floor(12.5% of width/height) from each edge',
}


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def transform(rgb, name, case_id, seed=42):
    if name not in TRANSFORMS:
        raise ValueError(f'Unknown transformation: {name}')
    height, width = rgb.shape[:2]
    metadata = {'decoded_shape': list(rgb.shape), 'crop_xyxy_decoded': None}
    pixels = rgb
    if name == 'horizontal_flip':
        pixels = rgb[:, ::-1].copy()
    elif name.startswith('rotate_'):
        angle = -10 if name == 'rotate_minus_10' else 10
        matrix = cv2.getRotationMatrix2D(((width - 1) / 2, (height - 1) / 2), angle, 1)
        pixels = cv2.warpAffine(rgb, matrix, (width, height), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_REFLECT_101)
    elif name.startswith('brightness_'):
        factor = .9 if name.endswith('090') else 1.1
        pixels = np.clip(np.rint(rgb.astype(np.float32) * factor), 0, 255).astype(np.uint8)
    elif name.startswith('contrast_'):
        factor = .9 if name.endswith('090') else 1.1
        mean = float(rgb.mean())
        pixels = np.clip(np.rint((rgb.astype(np.float32) - mean) * factor + mean), 0, 255).astype(np.uint8)
    elif name == 'gaussian_blur_sigma_1':
        pixels = cv2.GaussianBlur(rgb, (5, 5), 1., borderType=cv2.BORDER_REFLECT_101)
    elif name == 'gaussian_noise_sigma_5':
        noise_seed = int(hashlib.sha256(f'{seed}:{case_id}:{name}'.encode()).hexdigest()[:16], 16)
        noise = np.random.default_rng(noise_seed).normal(0, 5, rgb.shape)
        pixels = np.clip(np.rint(rgb.astype(np.float32) + noise), 0, 255).astype(np.uint8)
    elif name.startswith('center_crop_'):
        fraction = .05 if name.endswith('90') else .125
        dx, dy = int(width * fraction), int(height * fraction)
        metadata['crop_xyxy_decoded'] = [dx, dy, width - dx, height - dy]
        pixels = rgb[dy:height - dy, dx:width - dx].copy()
    return np.ascontiguousarray(pixels), metadata


def historical_representatives(members):
    development_groups = set(members.loc[members.split_v2.ne('test'), 'group_id'])
    held = members[members.split_v2.eq('test')].sort_values('image_id')
    if set(held.group_id) & development_groups:
        raise ValueError('Historical evaluation groups overlap training or validation')
    # Retain each label in a mixed-label group; total component weight stays one.
    return held.drop_duplicates(['group_id', 'canonical_label']).copy()


def cases(cfg):
    frozen = ROOT / 'outputs/results/reliability/phase3/protocol'
    identity, _ = load_frozen(frozen)
    members = pd.read_csv(frozen / 'memberships.csv')
    source = cfg['datasets']['primary']
    source_manifest = ROOT / cfg['paths']['manifests'] / f'{source}_manifest.csv'
    manifest = pd.read_csv(source_manifest).set_index('image_id')
    primary = historical_representatives(members)
    primary['expected_label'] = primary.canonical_label
    primary['source_sha256'] = primary.image_id.map(manifest.file_hash)
    primary['image_path'] = primary.relative_path.map(lambda value: str(ROOT / cfg['datasets']['sources'][source]['dir'] / value))
    primary['negative_kind'], primary['cohort'] = None, 'historical_test'
    external_manifest = ROOT / 'data/manifests/external_scin_experimental_v1/inventory.csv'
    external = pd.read_csv(external_manifest, dtype={'case_id': str})
    prior = json.loads((ROOT / 'outputs/results/reliability/scin/external_evaluation_v1/report.json').read_text())
    if sha(external_manifest) != prior['inventory_sha256']:
        raise ValueError('Previously audited SCIN inventory has changed')
    external = external[external.acquisition_role.eq('sealed_confirmation')].copy()
    external['expected_label'], external['source_sha256'] = external.mapped_label, external.file_hash
    external['image_path'] = external.relative_path.map(lambda value: str(ROOT / 'data/raw/scin' / value))
    external['cohort'] = 'scin_exposed_holdout'
    columns = ['image_id', 'group_id', 'expected_label', 'negative_kind', 'cohort', 'source_sha256', 'image_path']
    selected = pd.concat([primary[columns], external[columns]], ignore_index=True)
    selected['base_image_id'] = selected.cohort + ':' + selected.image_id
    if selected.base_image_id.duplicated().any() or selected.source_sha256.isna().any() or selected.group_id.isna().any():
        raise ValueError('Unique cases with audited content identities required')
    return selected, {'protocol_digest': identity['protocol_digest'], 'primary_manifest_sha256': sha(source_manifest),
                      'scin_inventory_sha256': sha(external_manifest), 'scin_baseline_model_sha256': prior['model_sha256']}


def rate_interval(rows, value, reference=None, *, replicates=2000, seed=42):
    if rows.empty:
        return {'rate': None, 'groups': 0, 'lower': None, 'upper': None, 'paired_delta': None,
                'paired_delta_lower': None, 'paired_delta_upper': None}
    means = rows.groupby('group_id', sort=True)[value].mean().to_numpy(float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(means), (replicates, len(means)))
    sample = means[draws].mean(axis=1)
    result = {'rate': float(means.mean()), 'groups': len(means),
              'lower': float(np.quantile(sample, .025)), 'upper': float(np.quantile(sample, .975))}
    if reference:
        baseline = rows.groupby('group_id', sort=True)[reference].mean().to_numpy(float)
        differences = (means - baseline)[draws].mean(axis=1)
        result.update(paired_delta=float((means - baseline).mean()),
                      paired_delta_lower=float(np.quantile(differences, .025)),
                      paired_delta_upper=float(np.quantile(differences, .975)))
    return result


def summarize(records, classes, *, replicates=2000):
    if records.duplicated(['base_image_id', 'transformation']).any():
        raise ValueError('Every case/transformation must occur exactly once')
    results = []
    for cohort, cohort_rows in records.groupby('cohort', sort=True):
        baseline = cohort_rows[cohort_rows.transformation.eq('original')].set_index('base_image_id').sort_index()
        if baseline.empty or set(cohort_rows.transformation) != set(TRANSFORMS):
            raise ValueError('A complete original/augmentation matrix is required')
        for name in TRANSFORMS:
            part = cohort_rows[cohort_rows.transformation.eq(name)].set_index('base_image_id').sort_index().copy()
            if (not part.index.equals(baseline.index)
                    or not part[['group_id', 'expected_label']].equals(baseline[['group_id', 'expected_label']])):
                raise ValueError('Augmentations changed case membership, labels or grouping')
            positive = part.expected_label.isin(classes)
            part['_correct'] = positive & part.head_label.notna() & part.head_label.eq(part.expected_label)
            part['_baseline_correct'] = positive & baseline.head_label.notna() & baseline.head_label.eq(baseline.expected_label)
            part['_reported'], part['_baseline_reported'] = part.reported_label.notna(), baseline.reported_label.notna()
            part['_head_stable'] = part.head_label.notna() & baseline.head_label.notna() & part.head_label.eq(baseline.head_label)
            part['_state_stable'] = (part.verdict.eq(baseline.verdict)
                                     & part.reported_label.fillna('__none__').eq(baseline.reported_label.fillna('__none__')))
            head = metrics(part, classes, weighting='equal_group', prediction='head_label', include_curve=False)
            public = metrics(part, classes, weighting='equal_group', include_curve=False)
            negative = part.negative_kind.eq('non_scalp')
            results.append({'cohort': cohort, 'transformation': name, 'images': len(part),
                'groups': int(part.group_id.nunique()), 'eligible': int(part.eligible.sum()),
                'positive_label_images': int(positive.sum()), 'non_scalp_images': int(negative.sum()),
                'head_label_agreement': rate_interval(part[positive], '_correct', '_baseline_correct', replicates=replicates),
                'head_macro_f1': head['macro_f1'], 'per_class_head': head['per_class'],
                'head_stability': rate_interval(part, '_head_stable', replicates=replicates),
                'public_state_stability': rate_interval(part, '_state_stable', replicates=replicates),
                'coverage': public['coverage'], 'supported_condition_coverage': public['supported_condition_coverage'],
                'selective_accuracy': public['selective_accuracy'],
                'non_scalp_false_reports': rate_interval(part[negative], '_reported', '_baseline_reported', replicates=replicates),
                'negative_group_wilson_interval': negative_group_interval(part),
                'verdict_counts': {str(k): int(v) for k, v in part.verdict.value_counts().items()}})
    return results


def run(destination, report_path):
    if destination.exists() or report_path.exists():
        raise FileExistsError('Choose new artifact/report destinations; prior evidence is preserved')
    resources = load_resources()
    if resources.model_error or resources.bundle['bundle_version'] != '3.0':
        raise ValueError('This frozen benchmark requires the provisioned legacy v3 model')
    selected, provenance = cases(resources.cfg)
    if resources.model_artifact_sha256 != provenance['scin_baseline_model_sha256']:
        raise ValueError('Active artifact differs from the previously evaluated baseline')
    destination.mkdir(parents=True)
    selected.to_csv(destination / 'cases.csv', index=False)
    policy = legacy_policy(resources.condition_thresholds, resources.ood_threshold)
    definition = {'schema': 'augmentation-robustness.v1', 'transformations': DESCRIPTIONS,
        'seed': 42, 'model_sha256': resources.model_artifact_sha256, 'policy_sha256': digest(policy),
        'preprocessing': resources.preprocessing_version, 'weights_sha256': resources.cfg['deep']['weights_sha256'],
        'case_manifest_sha256': sha(destination / 'cases.csv'),
        'source_sha256': sha(__file__), 'helper_sha256': sha(ROOT / 'scripts/experimental_scin_study.py'),
        'dependency_sha256': {name: sha(ROOT / name) for name in ['app/engine.py', 'src/scalptrack/deep.py',
            'src/scalptrack/decision_policy.py', 'src/scalptrack/reliability_metrics.py', 'src/scalptrack/reliability_protocol.py']},
        'provenance': provenance, 'packages': {p: version(p) for p in ['numpy', 'pandas', 'pillow', 'scikit-learn', 'torch']},
        'python': platform.python_version(), 'configured_torch_threads': resources.cfg['deep'].get('torch_threads'),
        'scope': 'exposed_historical_and_SCIN_regression_robustness_not_new_sealed_confirmation',
        'case_selection': 'first image ID per historical copy-group/label; all 122 previously evaluated SCIN cases',
        'annotation_scope': 'inherited folder/source-proxy labels; crops may remove label-defining content',
        'policy_scope': 'all arrays treated as transformed uploads; crop results do not validate ROI controls',
        'bootstrap': '2000 paired whole-original-group draws; equal total weight per original group',
        'training': False, 'threshold_tuning': False, 'promotion': False}
    write_json(destination / 'protocol.json', definition)
    (destination / 'source_snapshot.py').write_bytes(Path(__file__).read_bytes())
    expected = len(selected) * len(TRANSFORMS)
    records, pending = [], []
    started = time.perf_counter()
    inference_seconds, decode_seconds, augmentation_seconds = 0., 0., 0.
    model, scorer = resources.bundle['model'], resources.bundle['match_scorer']
    with (destination / 'predictions.jsonl').open('x', encoding='utf-8') as stream, threadpool_limits(limits=2):
        def flush():
            nonlocal inference_seconds
            if not pending:
                return
            tick = time.perf_counter()
            embedding = resources.backbone.embed([pixels for _, pixels in pending])
            probabilities = model.predict_proba(embedding)
            matches, similarities = scorer(embedding), scorer.nearest_similarity(embedding)
            inference_seconds += time.perf_counter() - tick
            for index, (item, _) in enumerate(pending):
                scores = dict(zip(map(str, scorer.match_classes), map(float, matches[index])))
                decision = decide(scores, {'similarity': float(similarities[index])},
                                  {'eligible': True, 'domain': 'full_image'}, policy)
                item.update(head_label=str(model.classes_[int(np.argmax(probabilities[index]))]),
                            head_scores=dict(zip(map(str, model.classes_), map(float, probabilities[index]))),
                            class_scores=scores, similarity=float(similarities[index]),
                            **{key: decision[key] for key in ['verdict', 'reported_label', 'accepted_labels', 'threshold_accepted_labels']})
                stream.write(json.dumps(item, allow_nan=False) + '\n')
                records.append(item)
            stream.flush()
            pending.clear()
            write_json(destination / 'progress.json', {'scored_variants': len(records), 'expected_variants': expected,
                       'elapsed_seconds': time.perf_counter() - started})
            print(f'[augmentation] {len(records)}/{expected} variants scored', flush=True)

        for case in selected.to_dict('records'):
            label = case['expected_label'] if pd.notna(case['expected_label']) else None
            negative = case['negative_kind'] if pd.notna(case['negative_kind']) else None
            base = {key: str(case[key]) for key in ['base_image_id', 'group_id', 'cohort']}
            base.update(expected_label=label, negative_kind=negative, source_sha256=case['source_sha256'])
            tick = time.perf_counter()
            try:
                path = Path(case['image_path'])
                if sha(path) != case['source_sha256']:
                    raise ValueError('Source image differs from frozen content identity')
                rgb = decode_upload(path.read_bytes())
                error = None
            except Exception as exc:
                rgb, error = None, str(exc)
            decode_seconds += time.perf_counter() - tick
            for name in TRANSFORMS:
                item = {**base, 'image_id': f"{case['base_image_id']}:{name}", 'transformation': name,
                        'eligible': False, 'head_label': None, 'reported_label': None,
                        'verdict': 'unavailable', 'accepted_labels': [], 'threshold_accepted_labels': []}
                try:
                    if error:
                        raise ValueError(error)
                    tick = time.perf_counter()
                    pixels, metadata = transform(rgb, name, case['base_image_id'])
                    augmentation_seconds += time.perf_counter() - tick
                    item.update(metadata, input_shape=list(pixels.shape), input_sha256=array_sha256(pixels))
                    if min(pixels.shape[:2]) < 128 or float(pixels.std()) < 4:
                        raise ValueError('Transformed image fails the upload size/uniformity contract')
                    item['eligible'] = True
                except Exception as exc:
                    item['error'] = str(exc)
                    records.append(item)
                    stream.write(json.dumps(item, allow_nan=False) + '\n')
                    continue
                pending.append((item, pixels))
                if len(pending) >= 32:
                    flush()
        flush()
    if len(records) != expected:
        raise AssertionError('A case or augmentation disappeared from the benchmark')
    classes = sorted(resources.bundle['classes'])
    summaries = summarize(pd.DataFrame(records), classes)
    report = {'status': 'completed_exposed_data_augmentation_benchmark', 'definition': definition,
        'original_images': len(selected), 'original_groups': int(selected.groupby('cohort').group_id.nunique().sum()),
        'evaluated_variants': len(records), 'inference_seconds': inference_seconds,
        'decode_seconds': decode_seconds, 'augmentation_seconds': augmentation_seconds,
        'elapsed_seconds': time.perf_counter() - started,
        'mean_inference_ms_per_eligible_variant': 1000 * inference_seconds / sum(row['eligible'] for row in records),
        'summaries': summaries}
    write_json(destination / 'report.json', report)
    flat = [{'cohort': row['cohort'], 'transformation': row['transformation'], 'images': row['images'], 'groups': row['groups'],
             'head_label_agreement': row['head_label_agreement']['rate'], 'head_macro_f1': row['head_macro_f1'],
             'head_stability': row['head_stability']['rate'], 'public_state_stability': row['public_state_stability']['rate'],
             'coverage': row['coverage'], 'selective_accuracy': row['selective_accuracy'],
             'non_scalp_false_reports': row['non_scalp_false_reports']['rate'], 'eligible': row['eligible']}
            for row in summaries]
    pd.DataFrame(flat).to_csv(destination / 'summary.csv', index=False)
    lines = ['# Augmentation robustness benchmark', '',
        f"Evaluated {len(records):,} inputs from {len(selected)} original images in {report['original_groups']} groups. "
        'The model and thresholds were frozen. No augmented input was used for training or tuning.', '',
        'Historical-test labels are publisher folder labels. SCIN positives are head/neck proxies; its 101 negatives '
        'are self-reported limb-site cases. Both evaluation sets were already exposed. These are regression/stress '
        'results, not new independent confirmation. Crops can remove relevant content and do not validate lesion ROIs.', '']
    pct = lambda value: '—' if value is None else f'{100 * value:.2f}%'
    for cohort in sorted(selected.cohort.unique()):
        lines += [f'## {cohort}', '',
            '| Transformation | Label agreement | Macro-F1 | Head stability | Report coverage | Non-scalp false reports |',
            '|---|---:|---:|---:|---:|---:|']
        for row in summaries:
            if row['cohort'] == cohort:
                f1 = '—' if row['head_macro_f1'] is None else f"{row['head_macro_f1']:.4f}"
                lines.append(f"| {row['transformation']} | {pct(row['head_label_agreement']['rate'])} | {f1} | "
                             f"{pct(row['head_stability']['rate'])} | {pct(row['coverage'])} | {pct(row['non_scalp_false_reports']['rate'])} |")
        lines.append('')
    lines += ['All rates give equal total weight to each original group. Head stability compares argmax labels '
        'with the original input. Label agreement is conditional on reference labels being available. '
        'Failed variants remain in denominators. The JSON report contains paired whole-group bootstrap intervals, '
        'per-class results and Wilson intervals for non-scalp false reports.', '',
        f"Inference: {inference_seconds:.2f} seconds total, {report['mean_inference_ms_per_eligible_variant']:.2f} ms per eligible "
        'variant amortized over batches of 32 for feature/score generation, excluding decoding, augmentation, '
        'decision-loop overhead and initial resource loading. '
        'These are local timings under concurrent workload.', '',
        f"Model SHA-256: `{resources.model_artifact_sha256}`. Private per-case artifacts: `{destination.relative_to(ROOT).as_posix()}`.", '']
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text('\n'.join(lines), encoding='utf-8')
    print(f'Benchmark complete: {report_path}; no training, threshold changes or promotion', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination', type=Path, default=ROOT / 'outputs/results/reliability/augmentation/external_benchmark_20261221')
    parser.add_argument('--report', type=Path, default=ROOT / 'reports/augmentation_benchmark_20261221.md')
    args = parser.parse_args()
    run(args.destination, args.report)
