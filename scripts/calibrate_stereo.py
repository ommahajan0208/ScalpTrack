"""Calibrate a fixed stereo rig from paired checkerboard captures."""

from __future__ import annotations

import argparse
from pathlib import Path

from scalptrack.stereo_capture import calibrate_checkerboard, save_json


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--left-dir", type=Path, required=True)
    ap.add_argument("--right-dir", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--cols", type=int, default=9, help="checkerboard inner corners")
    ap.add_argument("--rows", type=int, default=6, help="checkerboard inner corners")
    ap.add_argument("--square-size", type=float, required=True)
    ap.add_argument("--units", choices=("mm", "cm", "m"), default="mm")
    ap.add_argument("--calibration-id", default="")
    args = ap.parse_args(argv)
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    left = sorted(p for p in args.left_dir.iterdir() if p.suffix.lower() in extensions)
    right_by_name = {p.name: p for p in args.right_dir.iterdir() if p.suffix.lower() in extensions}
    right = [right_by_name[p.name] for p in left if p.name in right_by_name]
    left = [p for p in left if p.name in right_by_name]
    if len(left) < 6:
        raise SystemExit("Need at least six filename-matched left/right checkerboard pairs")
    calibration = calibrate_checkerboard(
        left, right, board_size=(args.cols, args.rows), square_size=args.square_size,
        units=args.units, calibration_id=args.calibration_id,
    )
    save_json(calibration, args.output)
    print(f"wrote {calibration['calibration_id']} using {calibration['n_pairs_detected']} detected pairs to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
