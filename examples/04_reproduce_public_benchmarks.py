"""Reproduce CPU throughput & invariant checks (plus optional public scroll paths).

Default mode runs quickly on deterministic synthetic volumes so any user can
verify their CPU build in a few seconds:

    python examples/04_reproduce_public_benchmarks.py --json bench.json

Pass optional public Herculaneum scroll files to benchmark real-volume pipelines
on the same CPU thread budget:

    python examples/04_reproduce_public_benchmarks.py --scroll-volume scan.zarr --mask m7_mask.zarr --field m7_prob.zarr
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import numpy as np
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import vesuvius_cpu_turbo as vct


def _bench_synthetic() -> dict:
    rng = np.random.default_rng(42)
    out: dict = {"mode": "synthetic", "omp_num_threads": os.environ.get("OMP_NUM_THREADS", "default")}

    # 1. ct_sieve_u8
    slab_u8 = np.clip(rng.normal(128.0, 28.0, (17, 512, 512)), 1, 255).astype(np.uint8)
    _ = vct.ct_sieve_u8(slab_u8, tile=256, step=256)
    t0 = time.perf_counter()
    _ = vct.ct_sieve_u8(slab_u8, tile=256, step=256)
    dt = time.perf_counter() - t0
    out["ct_sieve_u8_17x512x512"] = {"ms": round(dt * 1000.0, 2), "MB_per_s": round((slab_u8.nbytes / 1e6) / max(dt, 1e-9), 1)}

    # 2. geoseam_heal_3d
    z_idx = np.arange(33, dtype=np.float32)[:, None, None]
    vol_geo = (120.0 * np.exp(-0.5 * ((z_idx - 16.0) / 2.5) ** 2) + rng.normal(0, 2.0, (33, 256, 256))).astype(np.float32)
    _ = vct.geoseam_heal_3d(vol_geo)
    t0 = time.perf_counter()
    _ = vct.geoseam_heal_3d(vol_geo)
    dt = time.perf_counter() - t0
    out["geoseam_heal_3d_33x256x256"] = {"ms": round(dt * 1000.0, 2), "MB_per_s": round((vol_geo.nbytes / 1e6) / max(dt, 1e-9), 1)}

    # 3. phase_rand_3d PSD invariance
    vol_pr = rng.normal(0.0, 1.0, (17, 64, 64)).astype(np.float32)
    t0 = time.perf_counter()
    pr = vct.phase_rand_3d(vol_pr, seed=1)
    dt = time.perf_counter() - t0
    psd_a = np.abs(np.fft.fftn(vol_pr)) ** 2
    psd_b = np.abs(np.fft.fftn(pr)) ** 2
    rel_err = float(np.max(np.abs(psd_a - psd_b)) / (np.max(psd_a) + 1e-12))
    out["phase_rand_3d_17x64x64"] = {"ms": round(dt * 1000.0, 2), "psd_rel_err": rel_err}

    # 4. morse_bridge_cut_3d
    D, H, W = 48, 96, 96
    z_centers = [7, 15, 23, 31, 39]
    bridged = np.zeros((D, H, W), dtype=np.uint8)
    for zc in z_centers:
        bridged[zc - 1 : zc + 2, 4 : H - 4, 4 : W - 4] = 1
    for gi in range(len(z_centers) - 1):
        z0, z1 = z_centers[gi] + 2, z_centers[gi + 1] - 1
        bx = [22, 42, 62, 80][gi]
        for dy, dx in ((0, 0), (-22, -8), (22, 8), (0, -28)):
            yy, xx = int(np.clip(48 + dy, 12, H - 12)), int(np.clip(bx + dx, 12, W - 12))
            bridged[z0:z1, yy : yy + 1, xx : xx + 1] = 1
    t0 = time.perf_counter()
    _, st = vct.morse_bridge_cut_3d(bridged, None)
    dt = time.perf_counter() - t0
    out["morse_bridge_cut_3d_48x96x96"] = {"ms": round(dt * 1000.0, 2), "n_voxels_cut": int(st["n_voxels_cut"])}

    # 5. helmholtz_dehaze_3d[deblur]
    v_hh = np.full((64, 64, 64), 40.0, dtype=np.float32)
    for z0 in range(8, 56, 12):
        v_hh[z0 : z0 + 4, 6:58, 6:58] = 140.0
    v_hh = ndi.gaussian_filter(v_hh, sigma=1.1).astype(np.float32) + rng.normal(0.0, 3.0, (64, 64, 64)).astype(np.float32)
    t0 = time.perf_counter()
    _, hh_meta = vct.helmholtz_dehaze_3d(v_hh, mode="deblur", coord="isotropic", blind_scale=True, return_meta=True)
    dt = time.perf_counter() - t0
    out["helmholtz_dehaze_deblur_64x64x64"] = {
        "ms": round(dt * 1000.0, 2),
        "sigma_z": round(float(hh_meta["sigma_z"]), 4),
        "applied_scale": round(float(hh_meta["applied_scale"]), 4),
        "dc_ratio": round(float(hh_meta["dc_ratio"]), 6),
        "backend": hh_meta["backend"],
    }
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Reproduce CPU-only benchmarks and invariants.")
    p.add_argument("--scroll-volume", default=None, help="Optional real public .zarr/.tif/.npy volume for dehaze timing.")
    p.add_argument("--mask", default=None, help="Optional real public binary mask volume for bridge-cut timing.")
    p.add_argument("--field", default=None, help="Optional probability/CT guidance volume matching --mask.")
    p.add_argument("--tifxyz-dir", default=None, help="Optional real public VC3D .tifxyz directory for segment audit.")
    p.add_argument("--level", default="0", help="OME-Zarr pyramid level (default: 0).")
    p.add_argument("--json", default=None, help="Optional path to write JSON benchmark summary.")
    args = p.parse_args()

    res = _bench_synthetic()

    if args.scroll_volume:
        vol = np.asarray(vct.open_volume(args.scroll_volume, level=args.level), dtype=np.float32)
        t0 = time.perf_counter()
        _, meta = vct.helmholtz_dehaze_3d(vol, mode="deblur", coord="isotropic", blind_scale=True, return_meta=True)
        dt = time.perf_counter() - t0
        res["real_dehaze"] = {"shape": list(vol.shape), "ms": round(dt * 1000.0, 2), "meta": meta}

    if args.mask:
        t0 = time.perf_counter()
        post = vct.postprocess_villa_surface(args.mask, prob_path=args.field, level=args.level, return_volume=False)
        dt = time.perf_counter() - t0
        res["real_bridge_cut"] = {"ms": round(dt * 1000.0, 2), "report": post["report"]}

    if args.scroll_volume and args.tifxyz_dir:
        t0 = time.perf_counter()
        srv = vct.survey_villa_segment(args.scroll_volume, args.tifxyz_dir, level=args.level)
        dt = time.perf_counter() - t0
        res["real_segment_survey"] = {"ms": round(dt * 1000.0, 2), "report": srv["report"]}

    text = json.dumps(res, indent=2)
    print(text)
    if args.json:
        Path(args.json).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
