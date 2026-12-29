"""Command-line interface (`vesuvius-turbo`) for VC3D `.tifxyz` and OME-Zarr workflows."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import tifffile

from . import __version__
from ._loader import load_native_lib, native_lib_path
from .helmholtz_dehaze import helmholtz_dehaze_3d
from .orthnull_edgesnap import ct_edgesnap
from .report import (
    format_report_markdown,
    format_report_text,
    quality_report,
    report_to_json,
)
from .stream_metric import stream_tifxyz_metric
from .villa_adapter import (
    postprocess_villa_surface,
    preprocess_villa_slab,
)
from .zarr_io import cut_bridges_volume, heal_tifxyz_from_volume, open_volume, save_volume, screen_zarr_volume

_NATIVE_SPECS = (
    ("libtifxyz_metric", False),
    ("libfresnel_lock", False),
    ("libgeoseam_heal", False),
    ("libmetric_pullback", False),
    ("liborthnull_edgesnap", True),
    ("libgreek_comb", True),
    ("libscatter_relief", True),
    ("libct_sieve", False),
    ("libmorse_bridge", False),
    ("libhelmholtz_dehaze", True),
)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return str(obj)


def _parse_crop(raw: str | None) -> tuple[int, int, int, int] | None:
    if not raw:
        return None
    parts = raw.split(",")
    if len(parts) != 2 or ":" not in parts[0] or ":" not in parts[1]:
        raise ValueError(f"Expected --crop y0:y1,x0:x1, got {raw!r}")
    y0, y1 = [int(v) for v in parts[0].split(":")]
    x0, x1 = [int(v) for v in parts[1].split(":")]
    return (y0, y1, x0, x1)


def _parse_triple(raw: str) -> tuple[int, int, int]:
    parts = [int(v.strip()) for v in raw.split(",")]
    if len(parts) != 3:
        raise ValueError(f"Expected 3 comma-separated integers, got {raw!r}")
    return (parts[0], parts[1], parts[2])


def _load_2d(path: str | Path) -> np.ndarray:
    p = Path(path)
    if p.suffix.lower() == ".npy":
        return np.asarray(np.load(str(p)), dtype=np.float32)
    return np.asarray(tifffile.imread(str(p)), dtype=np.float32)


def _save_2d(arr: np.ndarray, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.suffix.lower() == ".npy":
        np.save(str(p), np.asarray(arr, dtype=np.float32))
    else:
        tifffile.imwrite(str(p), np.asarray(arr, dtype=np.float32))


def _cmd_info(_args: argparse.Namespace) -> int:
    here = Path(__file__).resolve().parent
    try:
        import zarr  # type: ignore
        zarr_status = f"installed ({getattr(zarr, '__version__', 'unknown')})"
    except ImportError:
        zarr_status = "not installed (pip install 'vesuvius-cpu-turbo[zarr]')"
    print(f"vesuvius-cpu-turbo {__version__}")
    print(f"OMP_NUM_THREADS: {os.environ.get('OMP_NUM_THREADS', 'default')}")
    print(f"zarr: {zarr_status}")
    print("Native libraries:")
    ok = True
    for stem, uses_mkl in _NATIVE_SPECS:
        lp = native_lib_path(here, stem)
        try:
            load_native_lib(lp, uses_mkl=uses_mkl)
            status = "OK"
        except Exception as exc:
            status = f"FAIL ({exc})"
            ok = False
        print(f"  - {lp.name}: {status} ({lp})")
    return 0 if ok else 1


def _cmd_survey(args: argparse.Namespace) -> int:
    res = stream_tifxyz_metric(args.tifxyz_dir, step_vox_um=args.step_um)
    summary = {
        "tifxyz_dir": str(args.tifxyz_dir),
        "k50": float(res["k50"]),
        "tot_area_cm2": float(res["tot_area_cm2"]),
        "peak_buf_mb": float(res.get("peak_buf_mb", 0.0)),
    }
    print(json.dumps(summary, indent=2, default=_json_default))
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=2, default=_json_default), encoding="utf-8")
    return 0


def _cmd_heal_surface(args: argparse.Namespace) -> int:
    crop = _parse_crop(args.crop)
    res = heal_tifxyz_from_volume(
        args.volume,
        args.tifxyz_dir,
        level=args.level,
        depth=args.depth,
        step_vox=args.step_vox,
        crop=crop,
        full_res=args.full_res,
    )
    out = save_volume(res["healed_slab"], args.output)
    if args.save_mid:
        _save_2d(res["healed_mid"], args.save_mid)
    print(json.dumps({
        "output": str(out),
        "shape": res["shape"],
        "bbox": res["bbox"],
        "cliff_frac": round(float(res["cliff_frac"]), 6),
        "save_mid": args.save_mid,
    }, indent=2))
    return 0


def _cmd_cut_bridges(args: argparse.Namespace) -> int:
    block_size = _parse_triple(args.block)
    out_mask, stats = cut_bridges_volume(
        args.mask_vol,
        field_path=args.field,
        level=args.level,
        block_size=block_size,
        halo=args.halo,
        bridge_thr=args.bridge_thr,
    )
    out = save_volume(out_mask, args.output)
    payload = dict(stats)
    payload["output"] = str(out)
    print(json.dumps(payload, indent=2, default=_json_default))
    return 0


def _cmd_screen(args: argparse.Namespace) -> int:
    res = screen_zarr_volume(
        args.volume,
        level=args.level,
        z_start=args.z_start,
        z_slices=args.z_slices,
        tile=args.tile,
        step=args.step,
    )
    print(json.dumps(res, indent=2, default=_json_default))
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=2, default=_json_default), encoding="utf-8")
    return 0


def _cmd_edgesnap(args: argparse.Namespace) -> int:
    prob = _load_2d(args.prob_img)
    guide = _load_2d(args.guide) if args.guide else None
    out = ct_edgesnap(
        prob,
        guide,
        psf_sig=args.psf_sig,
        n_rl=args.n_rl,
        n_shock=args.n_shock,
        snap_strength=args.snap_strength,
    )
    _save_2d(out, args.output)
    print(json.dumps({"output": str(args.output), "shape": list(out.shape)}, indent=2))
    return 0


def _cmd_dehaze(args: argparse.Namespace) -> int:
    vol = np.asarray(open_volume(args.volume, level=args.level), dtype=np.float32)
    out_vol, meta = helmholtz_dehaze_3d(
        vol,
        mode=args.mode,
        coord=args.coord,
        log_compress=args.log_compress,
        blind_scale=not args.no_blind_gate,
        return_meta=True,
    )
    out = save_volume(out_vol, args.output)
    payload = dict(meta)
    payload["output"] = str(out)
    payload["shape"] = list(out_vol.shape)
    print(json.dumps(payload, indent=2, default=_json_default))
    return 0


def _emit_report(rep: dict[str, Any], fmt: str, out_path: str | None) -> None:
    if fmt == "json":
        text = report_to_json(rep)
    elif fmt == "markdown":
        text = format_report_markdown(rep)
    else:
        text = format_report_text(rep)
    if out_path:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    print(text)


def _cmd_report(args: argparse.Namespace) -> int:
    mb = None if not args.mask_before else np.asarray(open_volume(args.mask_before, level=args.level))
    ma = None if not args.mask_after else np.asarray(open_volume(args.mask_after, level=args.level))
    gt = None if not args.gt_mask else np.asarray(open_volume(args.gt_mask, level=args.level))
    vb = None if not args.vol_before else np.asarray(open_volume(args.vol_before, level=args.level), dtype=np.float32)
    va = None if not args.vol_after else np.asarray(open_volume(args.vol_after, level=args.level), dtype=np.float32)
    cut_stats = json.loads(Path(args.stats_json).read_text(encoding="utf-8")) if args.stats_json else None
    dh_meta = json.loads(Path(args.dehaze_meta_json).read_text(encoding="utf-8")) if args.dehaze_meta_json else None
    field_used = True if args.field_used else (False if args.no_field_used else None)
    rep = quality_report(
        mask_before=mb,
        mask_after=ma,
        gt_mask=gt,
        cut_stats=cut_stats,
        field_used=field_used,
        tau=args.tau,
        vol_before=vb,
        vol_after=va,
        dehaze_meta=dh_meta,
    )
    _emit_report(rep, args.format, args.output)
    return 0


def _cmd_postprocess(args: argparse.Namespace) -> int:
    block_size = _parse_triple(args.block)
    res = postprocess_villa_surface(
        args.mask_vol,
        prob_path=args.prob,
        output_path=args.output,
        level=args.level,
        block_size=block_size,
        halo=args.halo,
        bridge_thr=args.bridge_thr,
        return_volume=False,
    )
    _emit_report(res["report"], args.format, args.report_out)
    return 0


def _cmd_preprocess(args: argparse.Namespace) -> int:
    crop = _parse_crop(args.crop)
    res = preprocess_villa_slab(
        args.volume,
        tifxyz_dir=args.tifxyz_dir,
        output_path=args.output,
        level=args.level,
        mode=args.mode,
        coord=args.coord,
        depth=args.depth,
        step_vox=args.step_vox,
        crop=crop,
        full_res=args.full_res,
        heal_seams=not args.no_heal,
        log_compress=args.log_compress,
        blind_scale=not args.no_blind_gate,
        return_volume=False,
    )
    _emit_report(res["report"], args.format, args.report_out)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="vesuvius-turbo",
        description="Pure-CPU toolkit for VC3D .tifxyz surfaces, OME-Zarr volumes, and topology cleanup.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("info", help="Show version, native library status, and optional Zarr availability.")
    sp.set_defaults(func=_cmd_info)

    sp = sub.add_parser("survey", help="Compute streaming Riemannian metric stats on a VC3D .tifxyz directory.")
    sp.add_argument("tifxyz_dir", help="Path to uncompressed strip-TIFF .tifxyz directory.")
    sp.add_argument("--step-um", type=float, default=8.64, help="Voxel size in micrometers (default: 8.64).")
    sp.add_argument("--json", default=None, help="Optional path to write full JSON output.")
    sp.set_defaults(func=_cmd_survey)

    sp = sub.add_parser("heal-surface", help="Sample a .tifxyz surface from OME-Zarr/TIFF and run geoseam_heal_3d.")
    sp.add_argument("volume", help="Path to .zarr, .tif/.tiff, or .npy 3D volume.")
    sp.add_argument("tifxyz_dir", help="Path to VC3D .tifxyz directory.")
    sp.add_argument("-o", "--output", required=True, help="Output path (.zarr, .tif, or .npy) for healed 3D slab.")
    sp.add_argument("--level", default="0", help="OME-Zarr pyramid level (default: 0).")
    sp.add_argument("--depth", type=int, default=33, help="Number of normal-offset layers (default: 33).")
    sp.add_argument("--step-vox", type=float, default=1.0, help="Spacing between layers in voxels (default: 1.0).")
    sp.add_argument("--crop", default=None, help="Optional crop in mesh coordinates: y0:y1,x0:x1.")
    sp.add_argument("--full-res", action="store_true", help="Upsample coarse .tifxyz coordinates using meta.json scale.")
    sp.add_argument("--save-mid", default=None, help="Optional path (.tif or .npy) to save healed 2D mid-slice.")
    sp.set_defaults(func=_cmd_heal_surface)

    sp = sub.add_parser("cut-bridges", help="Cut inter-sheet bridges in a 3D mask volume via morse_bridge_cut_3d.")
    sp.add_argument("mask_vol", help="Path to binary mask volume (.zarr, .tif, or .npy).")
    sp.add_argument("-o", "--output", required=True, help="Output path (.zarr, .tif, or .npy) for cleaned mask.")
    sp.add_argument("--field", default=None, help="Optional CT/probability guidance volume.")
    sp.add_argument("--level", default="0", help="OME-Zarr pyramid level (default: 0).")
    sp.add_argument("--block", default="64,128,128", help="Tile block size D,H,W (default: 64,128,128).")
    sp.add_argument("--halo", type=int, default=12, help="Tile overlap halo in voxels (default: 12).")
    sp.add_argument("--bridge-thr", type=float, default=0.04, help="Saddle bridgeness threshold (default: 0.04).")
    sp.set_defaults(func=_cmd_cut_bridges)

    sp = sub.add_parser("screen", help="Run fast uint8 CT screening on a Z-slab from OME-Zarr/TIFF.")
    sp.add_argument("volume", help="Path to .zarr, .tif/.tiff, or .npy 3D volume.")
    sp.add_argument("--level", default="0", help="OME-Zarr pyramid level (default: 0).")
    sp.add_argument("--z-start", type=int, default=0, help="Starting Z slice (default: 0).")
    sp.add_argument("--z-slices", type=int, default=33, help="Number of Z slices to read (default: 33).")
    sp.add_argument("--tile", type=int, default=256, help="Tile size (default: 256).")
    sp.add_argument("--step", type=int, default=256, help="Tile stride (default: 256).")
    sp.add_argument("--json", default=None, help="Optional path to write JSON output.")
    sp.set_defaults(func=_cmd_screen)

    sp = sub.add_parser("edgesnap", help="Sharpen a 2D probability map with zero-hallucination ct_edgesnap.")
    sp.add_argument("prob_img", help="Path to 2D probability map (.tif or .npy).")
    sp.add_argument("-o", "--output", required=True, help="Output path (.tif or .npy).")
    sp.add_argument("--guide", default=None, help="Optional 2D CT structural guide (.tif or .npy).")
    sp.add_argument("--psf-sig", type=float, default=4.0, help="PSF sigma in pixels (default: 4.0).")
    sp.add_argument("--n-rl", type=int, default=16, help="Richardson-Lucy iterations (default: 16).")
    sp.add_argument("--n-shock", type=int, default=12, help="Shock-TV iterations (default: 12).")
    sp.add_argument("--snap-strength", type=float, default=0.15, help="Guide snapping strength (default: 0.15).")
    sp.set_defaults(func=_cmd_edgesnap)

    sp = sub.add_parser("dehaze", help="Apply Huber-damped Helmholtz de-hazing to a 3D volume.")
    sp.add_argument("volume", help="Path to 3D volume (.zarr, .tif/.tiff, or .npy).")
    sp.add_argument("-o", "--output", required=True, help="Output path (.zarr, .tif, or .npy).")
    sp.add_argument("--level", default="0", help="OME-Zarr pyramid level (default: 0).")
    sp.add_argument("--mode", choices=["deblur", "topo_tangent"], default="deblur", help="Operator mode (default: deblur).")
    sp.add_argument("--coord", choices=["slab", "isotropic"], default="slab", help="Coordinate convention (default: slab).")
    sp.add_argument("--log-compress", type=float, default=0.0, help="Optional log-domain outlier compression strength (default: 0.0).")
    sp.add_argument("--no-blind-gate", action="store_true", help="Disable blind sigma_z auto-gating.")
    sp.set_defaults(func=_cmd_dehaze)

    sp = sub.add_parser("report", help="Generate structured quality & failure-mode diagnosis report.")
    sp.add_argument("--mask-before", default=None, help="Input binary mask volume.")
    sp.add_argument("--mask-after", default=None, help="Cleaned binary mask volume.")
    sp.add_argument("--gt-mask", default=None, help="Optional ground-truth mask volume.")
    sp.add_argument("--stats-json", default=None, help="Optional JSON stats file from cut-bridges.")
    sp.add_argument("--vol-before", default=None, help="Input 3D intensity volume.")
    sp.add_argument("--vol-after", default=None, help="Processed 3D intensity volume.")
    sp.add_argument("--dehaze-meta-json", default=None, help="Optional JSON metadata file from dehaze.")
    fg = sp.add_mutually_exclusive_group()
    fg.add_argument("--field-used", action="store_true", help="Record that soft prob/CT guidance was used.")
    fg.add_argument("--no-field-used", action="store_true", help="Record that field=None was used.")
    sp.add_argument("--level", default="0", help="OME-Zarr pyramid level (default: 0).")
    sp.add_argument("--tau", type=float, default=1.5, help="Surface-Dice tolerance in voxels (default: 1.5).")
    sp.add_argument("--format", choices=["text", "json", "markdown"], default="text", help="Output format (default: text).")
    sp.add_argument("-o", "--output", default=None, help="Optional path to write report text/JSON/Markdown.")
    sp.set_defaults(func=_cmd_report)

    sp = sub.add_parser("postprocess", help="Drop-in villa/surface_m7_nnunet bridge-cutting step + quality report.")
    sp.add_argument("mask_vol", help="Input binary mask volume (.zarr, .tif, or .npy).")
    sp.add_argument("--prob", default=None, help="Optional probability/CT guidance volume.")
    sp.add_argument("-o", "--output", default=None, help="Optional output path for cleaned mask.")
    sp.add_argument("--level", default="0", help="OME-Zarr pyramid level (default: 0).")
    sp.add_argument("--block", default="64,128,128", help="Tile block size D,H,W (default: 64,128,128).")
    sp.add_argument("--halo", type=int, default=12, help="Tile overlap halo in voxels (default: 12).")
    sp.add_argument("--bridge-thr", type=float, default=0.04, help="Saddle bridgeness threshold (default: 0.04).")
    sp.add_argument("--format", choices=["text", "json", "markdown"], default="text", help="Report format.")
    sp.add_argument("--report-out", default=None, help="Optional path to write quality report.")
    sp.set_defaults(func=_cmd_postprocess)

    sp = sub.add_parser("preprocess", help="Drop-in villa slab pre-processing (seam heal + Helmholtz de-haze).")
    sp.add_argument("volume", help="Path to 3D volume (.zarr, .tif/.tiff, or .npy).")
    sp.add_argument("--tifxyz-dir", default=None, help="Optional VC3D .tifxyz directory for normal-aligned sampling.")
    sp.add_argument("-o", "--output", default=None, help="Optional output path for processed volume.")
    sp.add_argument("--level", default="0", help="OME-Zarr pyramid level (default: 0).")
    sp.add_argument("--mode", choices=["deblur", "topo_tangent"], default="deblur", help="Helmholtz mode.")
    sp.add_argument("--coord", choices=["slab", "isotropic"], default="slab", help="Coordinate convention.")
    sp.add_argument("--depth", type=int, default=33, help="Slab depth when using --tifxyz-dir (default: 33).")
    sp.add_argument("--step-vox", type=float, default=1.0, help="Layer spacing in voxels (default: 1.0).")
    sp.add_argument("--crop", default=None, help="Optional crop y0:y1,x0:x1.")
    sp.add_argument("--full-res", action="store_true", help="Upsample coarse .tifxyz coordinates using meta.json scale.")
    sp.add_argument("--no-heal", action="store_true", help="Skip geoseam_heal_3d when --tifxyz-dir is supplied.")
    sp.add_argument("--log-compress", type=float, default=0.0, help="Optional log-domain outlier compression.")
    sp.add_argument("--no-blind-gate", action="store_true", help="Disable blind sigma_z auto-gating.")
    sp.add_argument("--format", choices=["text", "json", "markdown"], default="text", help="Report format.")
    sp.add_argument("--report-out", default=None, help="Optional path to write quality report.")
    sp.set_defaults(func=_cmd_preprocess)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
