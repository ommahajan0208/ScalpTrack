"""Freeze grouped protocols, evaluate deployed inference, and prepare training-only review.

Usage: python scripts/evaluate_reliability.py --snapshot
The destination must not already exist; baseline evidence is never overwritten.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import platform
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import pandas as pd

from scalptrack.config import load_config, project_path
from scalptrack.deep import config_hash


def freeze(cfg, protocol, destination):
    from scalptrack.reliability_protocol import UnsupportedExperiment, freeze_protocol
    source = cfg['datasets']['primary']
    try:
        return freeze_protocol(project_path(cfg, 'manifests', f'{source}_splits_v2.csv'), protocol, destination,
                               pd.read_csv(project_path(cfg, 'manifests', f'{source}_manifest.csv')))
    except UnsupportedExperiment as exc:
        destination.mkdir(parents=True, exist_ok=False)
        (destination / 'unsupported.json').write_text(json.dumps({
            'status': 'unsupported', 'reason': str(exc), 'training_started': False,
            'protocol_sha256': hashlib.sha256(protocol.read_bytes()).hexdigest(),
        }, indent=2), encoding='utf-8')
        raise


def evaluate_deployed(cfg, frozen, destination, role, external_manifest=None, image_root=None):
    """Evaluate actual decoded/downscaled app flow, preserving failed inputs in the denominator."""
    import sys
    import time

    import numpy as np

    from scalptrack import deep
    root = Path(cfg['root'])
    sys.path.insert(0, str(root))
    from app import engine

    source = cfg['datasets']['primary']
    split = project_path(cfg, 'manifests', f'{source}_splits_v2.csv')
    from scalptrack.reliability_protocol import load_frozen
    identity, protocol = load_frozen(frozen)
    if hashlib.sha256(split.read_bytes()).hexdigest() != identity['split_sha256']:
        raise ValueError('Split membership changed since protocol freeze')
    if external_manifest:
        rows = pd.read_csv(external_manifest)
        if 'acquisition_role' not in rows or set(rows.acquisition_role) != {'external_development'}:
            raise ValueError('Only external_development manifests may be evaluated during Phase 3')
        if image_root is None:
            raise ValueError('External evaluation requires --image-root')
        if rows.image_id.duplicated().any() or rows.group_id.isna().any():
            raise ValueError('Unique image IDs and known connected groups required')
        rows['canonical_label'] = rows.mapped_label
        role = 'external_development'
    else:
        rows = pd.read_csv(frozen / 'memberships.csv')
        rows = rows[rows.split_v2 == role]
    rows = rows.sort_values('image_id')
    if rows.empty:
        raise ValueError('No images in requested role')
    res = engine.load_resources(cfg['config_path'])
    if res.model_error:
        raise ValueError(res.model_error)
    destination.mkdir(parents=True, exist_ok=False)
    (destination / 'evaluation_definition.json').write_text(json.dumps({
        'protocol_digest': identity['protocol_digest'], 'role': role,
        'model_sha256': res.model_artifact_sha256, 'policy_id': res.policy_id,
        'config_hash': deep.config_hash(cfg),
        'source_manifest_sha256': hashlib.sha256(project_path(cfg, 'manifests', f'{source}_manifest.csv').read_bytes()).hexdigest(),
        'preprocessing_version': res.preprocessing_version,
        'domain': 'full_image_app_decode_and_downscale',
        'external_manifest_sha256': hashlib.sha256(external_manifest.read_bytes()).hexdigest() if external_manifest else None,
        'purpose': 'exposed_legacy_baseline_no_selection_or_independent_claim',
    }, indent=2), encoding='utf-8')
    records = []
    base = image_root if external_manifest else root / cfg['datasets']['sources'][source]['dir']
    with (destination / 'predictions.jsonl').open('x', encoding='utf-8') as output:
        for number, row in enumerate(rows.itertuples(), 1):
            started = time.perf_counter()
            rec = {'image_id': row.image_id, 'expected_label': None if pd.isna(row.canonical_label) else row.canonical_label,
                   'group_id': row.group_id, 'copy_group': getattr(row, 'copy_group_v2', None),
                   'patient_id': None if pd.isna(getattr(row, 'patient_id', None)) else row.patient_id,
                   'source_group': None if pd.isna(getattr(row, 'source_group', None)) else row.source_group,
                   'source': getattr(row, 'source', source), 'roi_domain': getattr(row, 'roi_domain', 'full_image'), 'role': role,
                   'head_label': None, 'legacy_match_label': None, 'reported_label': None,
                   'accepted_labels': [], 'confidence': None}
            for field in ('case_id', 'annotation_provenance', 'negative_kind', 'modality'):
                value = getattr(row, field, None)
                rec[field] = None if pd.isna(value) else value
            try:
                rgb = engine.decode_upload((base / row.relative_path).read_bytes())
                roi, transform = None, None
                bbox = getattr(row, 'bbox_xyxy', None)
                if isinstance(bbox, str) and bbox.strip():
                    from scalptrack.io_utils import load_image, map_roi
                    original = load_image(base / row.relative_path).rgb
                    transform = map_roi(original.shape, rgb.shape, tuple(json.loads(bbox)))
                    roi = tuple(transform['normalized_roi_xyxy'])
                result = engine.analyze(rgb, res, image_id=row.image_id, roi=roi, coordinate_transform=transform)['result']
                cls = result['classification']
                rec.update(cls)
                if cls['status'] != 'ok':
                    rec['rejection_reason'] = cls.get('reason', cls['status'])
                if cls['status'] == 'ok':
                    embedding = res.backbone.embed([result['_arrays']['roi_rgb']])
                    head_scores = res.bundle['match_scorer'].head.predict_proba(deep.normalise(embedding))[0]
                    rec.update(head_label=str(res.bundle['match_scorer'].head.classes_[int(np.argmax(head_scores))]),
                               head_scores=dict(zip(map(str, res.bundle['match_scorer'].head.classes_), map(float, head_scores))),
                               legacy_match_label=max(cls['class_scores'], key=cls['class_scores'].get))
                rec.update(confidence=cls['top_score'], timings_s=result['timings_s'])
            except (engine.UploadError, OSError, ValueError) as exc:
                rec.update(verdict='unavailable', rejection_reason=str(exc))
            rec['elapsed_s'] = time.perf_counter() - started
            output.write(json.dumps(rec, allow_nan=False) + '\n')
            output.flush()
            records.append(rec)
            if number % 100 == 0:
                print(f'[evaluate] {number}/{len(rows)}', flush=True)
    return summarize_predictions(pd.DataFrame(records), list(res.bundle['match_scorer'].match_classes), destination,
                                 bootstrap=protocol['bootstrap'])


def summarize_predictions(table, classes, destination, *, bootstrap=None):
    from scalptrack.reliability_metrics import metrics

    bootstrap = bootstrap or {'replicates': 2000, 'seed': 42, 'confidence': .95,
                              'unit': 'whole_connected_group', 'paired': True}
    if bootstrap['confidence'] != .95 or bootstrap['unit'] != 'whole_connected_group' or not bootstrap['paired']:
        raise ValueError('This protocol supports 95% paired whole-group bootstrap intervals')
    bootstrap_args = {'replicates': int(bootstrap['replicates']), 'seed': int(bootstrap['seed'])}
    csv_table = table.copy()
    for col in csv_table:
        if csv_table[col].map(lambda value: isinstance(value, (dict, list))).any():
            csv_table[col] = csv_table[col].map(lambda value: json.dumps(value) if isinstance(value, (dict, list)) else value)
    csv_table.to_csv(destination / 'predictions.csv', index=False)
    report = {weighting: {name: metrics(table, classes, weighting=weighting, prediction=column)
                         for name, column in [('deployed_policy', 'reported_label'), ('head_argmax', 'head_label'),
                                              ('legacy_match_argmax', 'legacy_match_label')]}
              for weighting in ('image', 'equal_group')}
    report['limitations'] = ['Exposed historical data; no independent generalization claim.',
                             'The saved policy_id identifies legacy ranking versus singleton abstention; scores are research only.']
    if not (~table.expected_label.isin(classes)).any():
        report['limitations'].append('No healthy/non-scalp negative support: false-report rate and its interval are undefined.')
    report['rejections'] = table.verdict.value_counts().to_dict()
    report['bootstrap'] = bootstrap
    report['domains'] = {domain: metrics(part, classes) for domain, part in table.groupby('roi_domain')}
    report['sources'] = {source: metrics(part, classes) for source, part in table.groupby('source')}
    # Paired uncertainty is over whole copy/identity groups, on the same observed images.
    from scalptrack.reliability_metrics import bootstrap_intervals, paired_group_bootstrap
    for weighting in ('image', 'equal_group'):
        left = table.copy()
        left['reported_label'] = left.head_label
        right = table.copy()
        statistic = lambda data, weighting=weighting: metrics(data, classes, weighting=weighting, include_curve=False)['macro_f1']
        report[weighting]['deployed_minus_head_macro_f1_interval'] = paired_group_bootstrap(left, right, statistic, **bootstrap_args)
        for name, column in [('deployed_policy', 'reported_label'), ('head_argmax', 'head_label'),
                             ('legacy_match_argmax', 'legacy_match_label')]:
            report[weighting][name]['intervals'] = bootstrap_intervals(table, classes, weighting=weighting, prediction=column, **bootstrap_args)
    (destination / 'metrics.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    return destination


def snapshot_baseline(cfg: dict, destination: Path, protocol_path: Path) -> Path:
    """Snapshot artifact identities and saved scores; never deserialize or modify the model."""
    root = Path(cfg["root"])
    source = cfg["datasets"]["primary"]
    paths = {
        "bundle": project_path(cfg, "models", source, "deep_bundle.joblib"),
        "sidecar": project_path(cfg, "models", source, "deep_bundle.json"),
        "metrics": project_path(cfg, "results", "model_v2", "metrics.json"),
        "manifest": project_path(cfg, "manifests", f"{source}_manifest.csv"),
        "split": project_path(cfg, "manifests", f"{source}_splits_v2.csv"),
        "config": Path(cfg["config_path"]),
        "protocol": protocol_path,
    }
    contents = {name: path.read_bytes() for name, path in paths.items()}
    sidecar = json.loads(contents["sidecar"])
    metrics = json.loads(contents["metrics"])
    split = pd.read_csv(io.BytesIO(contents["split"]))
    packages = {}
    for name in ("numpy", "pandas", "scikit-learn", "scikit-image", "opencv-python-headless",
                 "pillow", "joblib", "torch", "torchvision", "streamlit"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    snapshot = {
        "schema_version": "reliability-baseline.v1",
        "created_utc": datetime.now(UTC).isoformat(),
        "mode": "saved_evidence_only",
        "note": "Historical scores copied from disk; no inference, retraining, or model selection performed.",
        "artifacts": {
            name: {
                "path": path.relative_to(root).as_posix() if path.is_relative_to(root) else str(path),
                "sha256": hashlib.sha256(contents[name]).hexdigest(),
                "size_bytes": len(contents[name]),
            }
            for name, path in paths.items()
        },
        "config_hash": config_hash(cfg),
        "config": {k: v for k, v in cfg.items() if k not in ("root", "config_path")},
        "preprocessing_version": sidecar["preprocessing_version"],
        "model_id": sidecar["model_id"],
        "image_counts": split.groupby("split_v2").size().to_dict(),
        "group_counts": split.groupby("split_v2")["copy_group_v2"].nunique().to_dict(),
        "per_class_group_counts": split.groupby(["canonical_label", "split_v2"])["copy_group_v2"]
            .nunique().unstack(fill_value=0).to_dict(orient="index"),
        "versions": {"python": platform.python_version(), **packages},
        "sidecar": sidecar,
        "saved_metrics": metrics,
    }
    serialized = json.dumps(snapshot, indent=2, sort_keys=True) + "\n"
    # Exclusive directory creation prevents an accidental rerun from replacing evidence.
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "snapshot.json").write_text(serialized, encoding="utf-8")
    (destination / "protocol.md").write_bytes(contents["protocol"])
    return destination / "snapshot.json"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--snapshot", action="store_true")
    modes.add_argument("--freeze-protocol", action="store_true")
    modes.add_argument("--evaluate", action="store_true")
    modes.add_argument("--training-gallery", action="store_true")
    modes.add_argument("--summarize", action="store_true", help="Summarize saved predictions without rerunning inference")
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--config")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument('--frozen', type=Path, help='Previously frozen protocol directory')
    parser.add_argument('--role', choices=['validation', 'test'], default='test')
    parser.add_argument('--external-manifest', type=Path, help='External development only; sealed confirmation is forbidden')
    parser.add_argument('--image-root', type=Path)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    destination = args.out or project_path(cfg, "results", "reliability", "baseline" if args.snapshot else 'phase3')
    protocol = args.protocol or Path(cfg["root"]) / (
        "plan/refactor-inference-reliability-1.md" if args.snapshot else 'configs/reliability.yaml')
    try:
        if args.snapshot:
            result = snapshot_baseline(cfg, destination, protocol)
        elif args.freeze_protocol:
            result = freeze(cfg, protocol, destination)
        else:
            if not args.frozen:
                parser.error('--frozen is required for evaluation/gallery')
            if args.summarize:
                from scalptrack.reliability_protocol import load_frozen
                identity, protocol = load_frozen(args.frozen)
                if not args.predictions:
                    parser.error('--summarize requires --predictions')
                table = pd.read_json(args.predictions, lines=True)
                if table.image_id.duplicated().any():
                    raise ValueError('Summary requires unique image IDs')
                if not table.role.isin(['test', 'validation', 'external_development']).all() or table.role.nunique() != 1:
                    raise ValueError('Summary requires one exposed historical/validation or external development role')
                memberships = pd.read_csv(args.frozen / 'memberships.csv')
                if table.role.iloc[0] in ('test', 'validation'):
                    expected = memberships[memberships.split_v2 == table.role.iloc[0]].set_index('image_id').sort_index()
                    actual = table.set_index('image_id').sort_index()
                    if (not actual.index.equals(expected.index) or
                            actual.group_id.tolist() != expected.group_id.tolist() or
                            actual.expected_label.tolist() != expected.canonical_label.tolist()):
                        raise ValueError('Saved predictions do not cover the exact frozen membership/labels/groups')
                classes = sorted(memberships.canonical_label.unique())
                destination.mkdir(parents=True, exist_ok=False)
                (destination / 'summary_definition.json').write_text(json.dumps({
                    'protocol_digest': identity['protocol_digest'],
                    'source_predictions': str(args.predictions),
                    'source_predictions_sha256': hashlib.sha256(args.predictions.read_bytes()).hexdigest(),
                    'mode': 'saved_predictions_only_no_new_inference_or_selection',
                }, indent=2), encoding='utf-8')
                result = summarize_predictions(table, classes, destination, bootstrap=protocol['bootstrap'])
            elif args.evaluate:
                result = evaluate_deployed(cfg, args.frozen, destination, args.role, args.external_manifest, args.image_root)
            else:
                from reliability_data_review import training_gallery
                result = training_gallery(cfg, args.frozen, destination)
    except (FileExistsError, FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Reliability artifact saved: {result}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
