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

import pandas as pd

from scalptrack.audit import inspect_file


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
                     "relative_path": rel, "image_id": f"{source}:{digest[:16]}",
                     "file_hash": digest, "raw_label": raw_label,
                     "source_group": path.parent.as_posix(), "duplicate_group_id": digest,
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
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args(argv)
    mapping = json.loads(args.label_map.read_text(encoding="utf-8")) if args.label_map else {}
    manifest = build_external_manifest(args.root, args.source, source_url=args.url,
                                       license_name=args.license_name, version=args.version, label_map=mapping)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(args.output, index=False)
    print(f"[external] wrote {len(manifest)} rows to {args.output}; mapped={int((manifest['evaluation_role'] == 'mapped').sum()) if len(manifest) else 0}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
