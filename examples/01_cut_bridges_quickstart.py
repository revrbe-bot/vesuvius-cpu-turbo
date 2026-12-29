"""Quickstart: homotopy-guarded 3D Morse bridge cutting (`morse_bridge_cut_3d`).

Runs out-of-the-box on a synthetic 5-sheet, 16-bridge volume, or pass real
public `.zarr` / `.tif` / `.npy` masks via CLI flags:

    python examples/01_cut_bridges_quickstart.py
    python examples/01_cut_bridges_quickstart.py --mask mask.zarr --field prob.zarr -o clean.zarr
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import vesuvius_cpu_turbo as vct


def _make_synthetic_bridged() -> tuple[np.ndarray, np.ndarray]:
    D, H, W = 48, 96, 96
    z_centers = [7, 15, 23, 31, 39]
    gt = np.zeros((D, H, W), dtype=np.uint8)
    for zc in z_centers:
        gt[zc - 1 : zc + 2, 4 : H - 4, 4 : W - 4] = 1
    bridged = gt.copy()
    for gi in range(len(z_centers) - 1):
        z0, z1 = z_centers[gi] + 2, z_centers[gi + 1] - 1
        bx = [22, 42, 62, 80][gi]
        for dy, dx in ((0, 0), (-22, -8), (22, 8), (0, -28)):
            yy = int(np.clip(48 + dy, 12, H - 12))
            xx = int(np.clip(bx + dx, 12, W - 12))
            bridged[z0:z1, yy : yy + 1, xx : xx + 1] = 1
    return gt, bridged


def main() -> None:
    p = argparse.ArgumentParser(description="Cut microscopic inter-sheet bridges in a 3D mask.")
    p.add_argument("--mask", default=None, help="Optional input mask path (.zarr, .tif, .npy).")
    p.add_argument("--field", default=None, help="Optional probability/CT guidance volume.")
    p.add_argument("-o", "--output", default=None, help="Optional output path for cleaned mask.")
    p.add_argument("--level", default="0", help="OME-Zarr pyramid level (default: 0).")
    p.add_argument("--bridge-thr", type=float, default=0.04, help="Saddle bridgeness threshold.")
    p.add_argument("--block", default="64,128,128", help="Tile block size D,H,W for large volumes.")
    p.add_argument("--halo", type=int, default=12, help="Tile overlap halo in voxels.")
    p.add_argument("--report-json", default=None, help="Optional path to save JSON quality report.")
    args = p.parse_args()

    if args.mask:
        block_size = tuple(int(v) for v in args.block.split(","))
        res = vct.postprocess_villa_surface(
            args.mask,
            prob_path=args.field,
            output_path=args.output,
            level=args.level,
            block_size=block_size,  # type: ignore[arg-type]
            halo=args.halo,
            bridge_thr=args.bridge_thr,
            return_volume=False,
        )
        rep = res["report"]
    else:
        gt, bridged = _make_synthetic_bridged()
        cleaned, stats = vct.morse_bridge_cut_3d(bridged, None, bridge_thr=args.bridge_thr)
        if args.output:
            vct.save_volume(cleaned, args.output)
        rep = vct.quality_report(
            mask_before=bridged,
            mask_after=cleaned,
            gt_mask=gt,
            cut_stats=stats,
            field_used=None,
            title="Synthetic 5-sheet 16-bridge quickstart",
        )

    print(vct.format_report_text(rep))
    if args.report_json:
        Path(args.report_json).write_text(vct.report_to_json(rep), encoding="utf-8")


if __name__ == "__main__":
    main()
