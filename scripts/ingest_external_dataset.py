"""Create a source-aware, validation-only manifest for an external image source.

The command never copies images into the training source and never assigns an
unsupported label.  It records provenance and leaves unmapped labels as OOD.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from scalptrack.audit import OrbVerifier, duplicate_groups, inspect_file
from scalptrack.config import load_config, project_path
from scalptrack.io_utils import validate_roi


def assign_external_roles(manifest, root, *, metadata=None, existing=None, existing_root=None,
                          supported_classes=(), near_threshold=6):
    """Connect identities/copies before deterministic role assignment; existing overlaps quarantine.

    Existing must contain ALL historic split memberships. Decode reference pixels for
    transformation-aware near-copy checks rather than trusting incomplete hash sidecars.
    Source identifiers are supplied explicitly, never guessed from class directories.
    """
    from scalptrack.reliability_protocol import connected_groups

    rows = manifest.copy()
    for field in ('patient_id', 'case_id', 'source_group', 'parent_image_id', 'annotation_provenance',
                  'bbox_xyxy', 'requested_role', 'modality', 'negative_kind', 'review_status', 'reviewer'):
        rows[field] = None
    if metadata is not None:
        if metadata.relative_path.duplicated().any() or not set(metadata.relative_path) <= set(rows.relative_path):
            raise ValueError('Metadata requires unique known relative paths')
        allowed = ['relative_path', 'patient_id', 'case_id', 'source_group', 'parent_image_id',
                   'annotation_provenance', 'bbox_xyxy', 'requested_role', 'modality', 'negative_kind',
                   'review_status', 'reviewer']
        unknown = set(metadata) - set(allowed)
        if unknown:
            raise ValueError(f'Unknown metadata columns: {sorted(unknown)}')
        indexed = metadata.set_index('relative_path')
        for field in metadata.columns.drop('relative_path'):
            rows[field] = rows.relative_path.map(indexed[field])
    rows['mapped_label'] = rows.mapped_label.where(rows.mapped_label.isin(supported_classes))
    rows['evaluation_role'] = np.where(rows.mapped_label.notna(), 'mapped', 'ood_or_excluded')
    for index, row in rows.iterrows():
        bbox = row.bbox_xyxy
        if isinstance(bbox, str) and bbox.strip():
            bbox = json.loads(bbox)
        if isinstance(bbox, (list, tuple)):
            validate_roi((int(row.height_px), int(row.width_px), 3), tuple(bbox))
            rows.at[index, 'bbox_xyxy'] = json.dumps(bbox)
            if pd.isna(row.annotation_provenance) or not str(row.annotation_provenance).strip():
                raise ValueError('ROI annotations require explicit annotation provenance')
        elif bbox is not None and not (isinstance(bbox, float) and pd.isna(bbox)):
            raise ValueError('ROI must be JSON xyxy coordinates')
    if rows.empty:
        raise ValueError('No external images')
    if not rows.readable.all():
        raise ValueError('Unreadable external files must be excluded explicitly before ingestion')
    external_count = len(rows)
    old_info = []
    reference_paths = [root / path for path in rows.relative_path]
    if existing is not None:
        if existing_root is None:
            raise ValueError('Existing image root required for cross-split near-copy checking')
        for old in existing.itertuples():
            reference_root = Path(getattr(old, 'reference_root', existing_root))
            reference_path = reference_root / old.relative_path
            info = inspect_file(reference_path)
            if not info['readable']:
                raise ValueError(f'Cannot inspect existing reference: {old.relative_path}')
            old_info.append({**info, 'file_hash': info['file_hash']})
            reference_paths.append(reference_path)
    combined = pd.concat([rows, pd.DataFrame(old_info)], ignore_index=True)
    variants = np.array(combined.dhash_variants.tolist(), dtype=np.uint64)
    # Reuse the audited transform-aware hash + thumbnail + geometric verification
    # pipeline. Exact hashes always connect; uncertain visual identity needs review.
    copies = duplicate_groups(combined.file_hash.tolist(), variants, near_threshold,
                              thumbs=combined.thumb.tolist(), verify_pair=OrbVerifier(reference_paths), workers=2)
    # duplicate_groups returns integer component indices.
    rows['copy_group_v2'] = copies.group_idx[:external_count].astype(str)
    rows['split_v2'] = 'external_unassigned'
    rows['canonical_label'] = rows.mapped_label
    rows['dataset_source'] = rows.source
    rows = connected_groups(rows)
    # Explicit linked parent IDs must refer to a known input. Link crops to their
    # parent even when the parent has no parent_image_id field of its own.
    parent_map = dict(zip(rows.image_id, rows.group_id))
    links = {}
    def find(group):
        while group in links:
            group = links[group]
        return group
    for row in rows.itertuples():
        parent = row.parent_image_id
        if pd.notna(parent) and str(parent).strip():
            if parent not in parent_map:
                raise ValueError('Linked parent image must be ingested in the same inventory')
            a, b = find(row.group_id), find(parent_map[parent])
            if a != b:
                links[max(a, b)] = min(a, b)
    rows['group_id'] = rows.group_id.map(find)
    overlapping = set(copies.group_idx[external_count:])
    overlap_groups = set(rows.loc[rows.copy_group_v2.isin({str(v) for v in overlapping}), 'group_id'])
    # Also protect explicitly known patient/case/source identities against existing splits.
    if existing is not None:
        for field in ('patient_id', 'case_id', 'source_group'):
            if field in existing:
                known = set(existing[field].dropna().astype(str)) - {''}
                overlap_groups.update(rows.loc[rows[field].astype(str).isin(known), 'group_id'])
    roles = {}
    for group, part in rows.groupby('group_id'):
        requested = set(part.requested_role.dropna()) - {''}
        if not requested <= {'external_development', 'sealed_confirmation'} or len(requested) > 1:
            raise ValueError('Conflicting or unsupported roles in a connected identity/copy group')
        # Stable hash of sorted image content identities, independent of row order.
        digest = hashlib.sha256('|'.join(sorted(set(part.file_hash))).encode()).hexdigest()
        roles[group] = ('quarantined_existing_overlap' if group in overlap_groups else
                        next(iter(requested)) if requested else
                        'external_development' if int(digest[:8], 16) % 2 == 0 else 'sealed_confirmation')
    rows['acquisition_role'] = rows.group_id.map(roles)
    rows['roi_domain'] = np.where(rows.bbox_xyxy.notna(), 'manually_annotated_roi', 'full_image')
    rows['duplicate_group_id'] = rows.group_id
    return rows.drop(columns=['dhash_variants', 'thumb'], errors='ignore')


def build_external_manifest(root: Path, source: str, *, source_url: str, license_name: str,
                            version: str, label_map: dict[str, str] | None = None) -> pd.DataFrame:
    rows = []
    for path in sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in
                       {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}):
        rel = path.relative_to(root).as_posix()
        raw_label = path.parent.name
        mapped = (label_map or {}).get(raw_label)
        info = inspect_file(path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        rows.append({"source": source, "source_url": source_url, "license": license_name,
                     "source_version": version, "access_date": str(date.today()),
                     "relative_path": rel, "image_id": f"{source}:{hashlib.sha256(rel.encode()).hexdigest()[:20]}",
                     "file_hash": digest, "raw_label": raw_label,
                     "source_group": None, "duplicate_group_id": digest,
                     "mapped_label": mapped if mapped else None,
                     "evaluation_role": "mapped" if mapped else "ood_or_excluded",
                     **info})
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--url", required=True)
    ap.add_argument("--license", required=True, dest="license_name")
    ap.add_argument("--version", required=True)
    ap.add_argument("--label-map", type=Path, help="JSON object mapping source labels to supported labels")
    ap.add_argument("--output", type=Path, required=True, help='New private inventory directory; writes separate development/confirmation/quarantine manifests')
    ap.add_argument('--metadata', type=Path, help='CSV keyed by relative_path; patient/case/source IDs, JSON bbox_xyxy, annotation provenance, requested_role')
    ap.add_argument('--config')
    ap.add_argument('--reference-manifest', type=Path, action='append', default=[], help='Additional previously ingested source/role inventory (repeat with --reference-root)')
    ap.add_argument('--reference-root', type=Path, action='append', default=[])
    args = ap.parse_args(argv)
    mapping = json.loads(args.label_map.read_text(encoding="utf-8")) if args.label_map else {}
    manifest = build_external_manifest(args.root, args.source, source_url=args.url,
                                       license_name=args.license_name, version=args.version, label_map=mapping)
    cfg = load_config(args.config)
    primary = cfg['datasets']['primary']
    existing = pd.read_csv(project_path(cfg, 'manifests', f'{primary}_manifest.csv'))
    split = pd.read_csv(project_path(cfg, 'manifests', f'{primary}_splits_v2.csv'))
    existing = existing.merge(split[['image_id', 'copy_group_v2', 'split_v2']], on='image_id', validate='one_to_one')
    existing['reference_root'] = str(Path(cfg['root']) / cfg['datasets']['sources'][primary]['dir'])
    if len(args.reference_manifest) != len(args.reference_root):
        ap.error('Each --reference-manifest requires a corresponding --reference-root')
    references = [existing]
    for manifest_path, reference_root in zip(args.reference_manifest, args.reference_root):
        reference = pd.read_csv(manifest_path)
        reference['reference_root'] = str(reference_root)
        references.append(reference)
    existing = pd.concat(references, ignore_index=True)
    classes = sorted(split.canonical_label.unique())
    manifest = assign_external_roles(manifest, args.root,
                                    metadata=pd.read_csv(args.metadata) if args.metadata else None,
                                    existing=existing,
                                    existing_root=Path(cfg['root']) / cfg['datasets']['sources'][primary]['dir'],
                                    supported_classes=classes)
    args.output.mkdir(parents=True, exist_ok=False)
    # All images are inventoried before any scoring. Confirmation stays separate.
    for role, part in manifest.groupby('acquisition_role'):
        part.to_csv(args.output / f'{role}.csv', index=False)
    support = manifest.assign(class_or_negative=manifest.mapped_label.fillna('ood_or_unsupported')).groupby(
        ['acquisition_role', 'class_or_negative', 'roi_domain'], dropna=False
    ).agg(images=('image_id', 'size'), connected_copy_identity_groups=('group_id', 'nunique'),
          known_subject_ids=('patient_id', 'nunique'), known_case_ids=('case_id', 'nunique')).reset_index()
    support['qualification_status'] = 'requires_source_specific_rights_mapping_and_qualified_review'
    support.to_csv(args.output / 'support.csv', index=False)
    (args.output / 'inventory.json').write_text(json.dumps({
        'source': args.source, 'manifest_sha256': hashlib.sha256(manifest.to_csv(index=False).encode()).hexdigest(),
        'existing_split_sha256': hashlib.sha256(project_path(cfg, 'manifests', f'{primary}_splits_v2.csv').read_bytes()).hexdigest(),
        'reference_manifests': [{'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
                                for path in args.reference_manifest],
        'roles': manifest.acquisition_role.value_counts().to_dict(),
        'note': 'Validation-only; sealed confirmation must not be used for selection or galleries.',
    }, indent=2), encoding='utf-8')
    print(f"[external] wrote {len(manifest)} rows to {args.output}; mapped={int((manifest['evaluation_role'] == 'mapped').sum()) if len(manifest) else 0}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
