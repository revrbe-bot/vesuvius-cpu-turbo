"""Quickstart: Huber-damped Helmholtz de-hazing (`helmholtz_dehaze_3d`).

Runs out-of-the-box on a synthetic Paganin-blurred 4-sheet slab containing a
high-attenuation mineral inclusion (plus a pure-noise identity check), or pass
real public `.zarr` / `.tif` / `.npy` volumes via CLI flags:

    python examples/02_helmholtz_dehaze_quickstart.py
    python examples/02_helmholtz_dehaze_quickstart.py --volume slab.zarr --mode deblur --coord slab -o dehazed.zarr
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
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import vesuvius_cpu_turbo as vct


def _make_synthetic_paganin() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(11)
    D, H, W = 48, 64, 64
    gt = np.full((D, H, W), 40.0, dtype=np.float32)
    for z0 in (8, 13, 19, 25):
        gt[z0 : z0 + 3, 4 : H - 4, 4 : W - 4] = 140.0
    mineral = np.zeros((D, H, W), dtype=bool)
    mineral[34:38, 30:35, 30:35] = True
    gt[mineral] = 590.0
    noisy = gt + rng.normal(0.0, 4.0, (D, H, W)).astype(np.float32)
    pag = ndi.gaussian_filter(noisy, sigma=(1.15, 0.70, 0.70)).astype(np.float32)
    noise_ctrl = rng.normal(0.0, 1.0, (32, 48, 48)).astype(np.float32)
    return pag, mineral, noise_ctrl


def main() -> None:
    p = argparse.ArgumentParser(description="Run Huber-damped Helmholtz de-hazing with blind sigma_z gating.")
    p.add_argument("--volume", default=None, help="Optional input volume (.zarr, .tif, .npy).")
    p.add_argument("-o", "--output", default=None, help="Optional output volume path.")
    p.add_argument("--level", default="0", help="OME-Zarr pyramid level (default: 0).")
    p.add_argument("--mode", choices=["deblur", "topo_tangent"], default="deblur")
    p.add_argument("--coord", choices=["slab", "isotropic"], default="slab")
    p.add_argument("--log-compress", type=float, default=0.0, help="Optional log-domain outlier compression.")
    p.add_argument("--no-blind-gate", action="store_true", help="Disable blind sigma_z auto-gating.")
    p.add_argument("--report-json", default=None, help="Optional path to save JSON quality report.")
    args = p.parse_args()

    if args.volume:
        vol_in = np.asarray(vct.open_volume(args.volume, level=args.level), dtype=np.float32)
        mineral_mask = None
        mineral_base = None
        noise_ctrl = None
        has_tifxyz = args.coord == "slab"
    else:
        vol_in, mineral_mask, noise_ctrl = _make_synthetic_paganin()
        mineral_base = 590.0
        has_tifxyz = True

    out_vol, meta = vct.helmholtz_dehaze_3d(
        vol_in,
        mode=args.mode,
        coord=args.coord,
        log_compress=args.log_compress,
        blind_scale=not args.no_blind_gate,
        return_meta=True,
    )
    wiener = vct.wiener_iso_3d(vol_in, alpha=1.17, lam=0.005) if vol_in.size <= (128 ** 3) else None
    if args.output:
        vct.save_volume(out_vol, args.output)

    rep = vct.quality_report(
        vol_before=vol_in,
        vol_after=out_vol,
        dehaze_meta=meta,
        wiener_ref=wiener,
        mineral_mask=mineral_mask,
        mineral_baseline=mineral_base,
        has_tifxyz=has_tifxyz,
        title="Helmholtz de-hazing quickstart",
    )
    print(vct.format_report_text(rep))

    if noise_ctrl is not None:
        out_n, meta_n = vct.helmholtz_dehaze_3d(
            noise_ctrl, mode="deblur", coord="isotropic", blind_scale=True, return_meta=True
        )
        drift = float(np.max(np.abs(out_n - noise_ctrl)))
        print(f"Pure-noise blind gate check: sigma_z={meta_n['sigma_z']:.4f}, applied_scale={meta_n['applied_scale']:.3f}, max_diff={drift:.6f}")

    if args.report_json:
        Path(args.report_json).write_text(vct.report_to_json(rep), encoding="utf-8")


if __name__ == "__main__":
    main()
