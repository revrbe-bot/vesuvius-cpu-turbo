"""End-to-end VC3D `.tifxyz` + OME-Zarr/TIFF audit, seam healing, and de-hazing pipeline.

Runs out-of-the-box using a synthetic undulating sheet with a step seam stored
in a temporary OME-Zarr (or TIFF if `zarr` is absent) + `.tifxyz` directory, or
accepts real public paths via CLI flags:

    python examples/03_heal_tifxyz_zarr_pipeline.py
    python examples/03_heal_tifxyz_zarr_pipeline.py --volume scroll.zarr --tifxyz-dir seg.tifxyz -o slab.zarr
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import numpy as np
import tifffile

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import vesuvius_cpu_turbo as vct


def _build_synthetic_scene(td: Path) -> tuple[Path, Path]:
    try:
        import zarr  # type: ignore  # noqa: F401
        ext = ".zarr"
    except ImportError:
        ext = ".tif"

    rng = np.random.default_rng(7)
    D, H, W = 40, 128, 128
    yy, xx = np.meshgrid(np.arange(H, dtype=np.float32), np.arange(W, dtype=np.float32), indexing="ij")
    z_surf = 20.0 + 1.5 * np.sin(xx / 24.0) + np.where(xx >= 64.0, 2.5, 0.0)
    z_grid = np.arange(D, dtype=np.float32)[:, None, None]
    vol = (120.0 * np.exp(-0.5 * ((z_grid - z_surf[None]) / 2.2) ** 2) + rng.normal(0.0, 2.0, (D, H, W))).astype(np.float32)

    vol_path = td / f"scroll{ext}"
    vct.save_volume(vol, vol_path, chunks=(16, 64, 64))

    txd = td / "segment.tifxyz"
    txd.mkdir()
    tifffile.imwrite(txd / "x.tif", xx.astype(np.float32), compression=None)
    tifffile.imwrite(txd / "y.tif", yy.astype(np.float32), compression=None)
    tifffile.imwrite(txd / "z.tif", np.full((H, W), 20.0, dtype=np.float32), compression=None)
    (txd / "meta.json").write_text(json.dumps({"scale": [1.0, 1.0]}), encoding="utf-8")
    return vol_path, txd


def _parse_crop(raw: str | None) -> tuple[int, int, int, int] | None:
    if not raw:
        return None
    p0, p1 = raw.split(",")
    y0, y1 = [int(v) for v in p0.split(":")]
    x0, x1 = [int(v) for v in p1.split(":")]
    return (y0, y1, x0, x1)


def _run(args: argparse.Namespace, vol_path: Path, txd: Path) -> dict:
    crop = _parse_crop(args.crop)
    survey = vct.survey_villa_segment(
        vol_path,
        txd,
        level=args.level,
        depth=args.depth,
        step_vox=args.step_vox,
        crop=crop,
        full_res=args.full_res,
    )
    print(vct.format_report_text(survey["report"]))
    print()

    prep = vct.preprocess_villa_slab(
        vol_path,
        tifxyz_dir=txd,
        output_path=args.output,
        level=args.level,
        mode=args.mode,
        coord="slab",
        depth=args.depth,
        step_vox=args.step_vox,
        crop=crop,
        full_res=args.full_res,
        heal_seams=True,
        return_volume=bool(args.save_mid),
    )
    if args.save_mid and prep["volume"] is not None:
        mid = prep["volume"][args.depth // 2]
        tifffile.imwrite(args.save_mid, np.asarray(mid, dtype=np.float32))
    print(vct.format_report_text(prep["report"]))
    return {"survey": survey["report"], "preprocess": prep["report"]}


def main() -> None:
    p = argparse.ArgumentParser(description="Audit, seam-heal, and de-haze a VC3D .tifxyz segment.")
    p.add_argument("--volume", default=None, help="Optional .zarr, .tif, or .npy volume.")
    p.add_argument("--tifxyz-dir", default=None, help="Optional VC3D .tifxyz directory.")
    p.add_argument("--level", default="0", help="OME-Zarr pyramid level (default: 0).")
    p.add_argument("--depth", type=int, default=33, help="Slab depth (default: 33).")
    p.add_argument("--step-vox", type=float, default=1.0, help="Layer spacing in voxels (default: 1.0).")
    p.add_argument("--crop", default=None, help="Optional crop y0:y1,x0:x1.")
    p.add_argument("--full-res", action="store_true", help="Upsample coarse .tifxyz coords using meta.json scale.")
    p.add_argument("--mode", choices=["deblur", "topo_tangent"], default="deblur")
    p.add_argument("-o", "--output", default=None, help="Optional output path for processed slab.")
    p.add_argument("--save-mid", default=None, help="Optional path (.tif) for healed mid slice.")
    p.add_argument("--report-json", default=None, help="Optional path to save combined JSON report.")
    args = p.parse_args()

    if bool(args.volume) != bool(args.tifxyz_dir):
        p.error("Provide both --volume and --tifxyz-dir, or omit both to use synthetic data.")

    if args.volume and args.tifxyz_dir:
        payload = _run(args, Path(args.volume), Path(args.tifxyz_dir))
    else:
        with tempfile.TemporaryDirectory() as td:
            vol_path, txd = _build_synthetic_scene(Path(td))
            payload = _run(args, vol_path, txd)

    if args.report_json:
        Path(args.report_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
