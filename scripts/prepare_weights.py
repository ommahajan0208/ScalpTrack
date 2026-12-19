"""Verify/import local weights; download the linked asset only with --download."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import urllib.request
from pathlib import Path

from scalptrack.config import load_config

URL = "https://download.pytorch.org/models/mobilenet_v2-7ebf99e0.pth"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-file", type=Path, help="existing local pretrained weight file")
    parser.add_argument(
        "--download",
        action="store_true",
        help="explicitly provision the official linked weights during setup",
    )
    args = parser.parse_args(argv)
    if args.from_file and args.download:
        parser.error("Choose --from-file or --download")
    cfg = load_config()
    target = Path(cfg["root"]) / cfg["deep"]["weights_path"]
    expected = cfg["deep"]["weights_sha256"]
    target.parent.mkdir(parents=True, exist_ok=True)
    if args.from_file or args.download:
        temporary = target.with_suffix(".pending")
        try:
            if args.from_file:
                shutil.copyfile(args.from_file, temporary)
            else:
                with urllib.request.urlopen(URL, timeout=60) as source, temporary.open("wb") as output:
                    shutil.copyfileobj(source, output)
            if hashlib.sha256(temporary.read_bytes()).hexdigest() != expected:
                raise RuntimeError("Local weight checksum mismatch")
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
    if not target.is_file():
        parser.error(
            f"Local weights missing: {target}. Supply --from-file or explicitly provision with --download; inference never fetches weights."
        )
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    if digest != expected:
        raise RuntimeError(f"Weight checksum mismatch: {target}")
    target.with_suffix(".json").write_text(
        json.dumps(
            {
                "url": URL,
                "sha256": digest,
                "backbone": "mobilenet_v2",
                "weights": "IMAGENET1K_V1",
                "reference": "https://docs.pytorch.org/vision/0.21/models/generated/torchvision.models.mobilenet_v2.html",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Offline weights ready: {target}")


if __name__ == "__main__":
    main()
