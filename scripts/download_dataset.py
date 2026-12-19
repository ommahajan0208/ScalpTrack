"""Import existing local dataset files. Historical filename; no network fetching."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import zipfile
from pathlib import Path

from scalptrack.config import load_config
from scalptrack.io_utils import file_sha256


def import_archive(archive: Path, destination: Path) -> None:
    archive = archive.resolve(strict=True)
    destination = destination.resolve()
    with zipfile.ZipFile(archive) as data:
        targets = [(entry, (destination / entry.filename).resolve()) for entry in data.infolist()]
        for entry, target in targets:
            if not target.is_relative_to(destination):
                raise ValueError(f"Unsafe archive path: {entry.filename}")
        for entry, target in targets:
            if entry.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            elif not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                with data.open(entry) as source, target.open("xb") as output:
                    shutil.copyfileobj(source, output)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source")
    parser.add_argument("--archive", type=Path, help="existing local ZIP (default: project archive.zip)")
    parser.add_argument("--record-only", action="store_true")
    parser.add_argument("--version")
    args = parser.parse_args(argv)
    cfg = load_config()
    source = args.source or cfg["datasets"]["primary"]
    settings = cfg["datasets"]["sources"][source]
    destination = Path(cfg["root"]) / settings["dir"]
    archive = args.archive or Path(cfg["root"]) / "archive.zip"
    if not args.record_only:
        if not archive.is_file():
            parser.error(
                f"Local archive missing: {archive}. Supply --archive or use --record-only; network fetching is disabled."
            )
        import_archive(archive, destination)
    if not destination.is_dir() or not any(destination.iterdir()):
        parser.error(f"No extracted local dataset at {destination}")
    metadata = destination / "SOURCE_INFO.json"
    info = json.loads(metadata.read_text(encoding="utf-8")) if metadata.exists() else {}
    info.update(
        {
            "url": settings.get("url"),
            "license": settings.get("license"),
            "version": args.version or settings.get("version"),
            "import_date": dt.date.today().isoformat(),
            "method": "local archive import" if not args.record_only else "local extracted data",
        }
    )
    if not args.record_only:
        info["archive_sha256"] = file_sha256(archive)
    metadata.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"Local dataset ready: {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
