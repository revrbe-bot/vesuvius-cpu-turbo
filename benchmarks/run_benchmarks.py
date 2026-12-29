"""CPU-only throughput benchmark suite for `vesuvius-cpu-turbo`."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import vesuvius_cpu_turbo as vct


def main() -> None:
    rng = np.random.default_rng(42)
    results: dict = {}

    slab_u8 = np.clip(rng.normal(128.0, 28.0, (33, 1024, 1024)), 1, 255).astype(np.uint8)
    _ = vct.ct_sieve_u8(slab_u8, tile=256, step=256)
    t0 = time.perf_counter()
    for _ in range(5):
        _ = vct.ct_sieve_u8(slab_u8, tile=256, step=256)
    dt = (time.perf_counter() - t0) / 5
    mbs = (slab_u8.nbytes / 1e6) / dt
    results["ct_sieve_u8_33x1024x1024"] = dict(ms=round(dt * 1000, 2), MB_per_s=round(mbs, 1))
    print(f"ct_sieve_u8 (33x1024^2): {dt*1000:.2f} ms | {mbs:.1f} MB/s")

    z_idx = np.arange(33, dtype=np.float32)[:, None, None]
    vol_geo = (120.0 * np.exp(-0.5 * ((z_idx - 16.0) / 2.5) ** 2) + rng.normal(0, 2.0, (33, 512, 512))).astype(np.float32)
    _ = vct.geoseam_heal_3d(vol_geo)
    t0 = time.perf_counter()
    for _ in range(3):
        _ = vct.geoseam_heal_3d(vol_geo)
    dt = (time.perf_counter() - t0) / 3
    mbs = (vol_geo.nbytes / 1e6) / dt
    results["geoseam_heal_3d_33x512x512"] = dict(ms=round(dt * 1000, 2), MB_per_s=round(mbs, 1))
    print(f"geoseam_heal_3d (33x512^2): {dt*1000:.2f} ms | {mbs:.1f} MB/s")

    img256 = rng.normal(0, 1, (256, 256)).astype(np.float32)
    _ = vct.ewa_pullback_2d(img256, 4.0, 0.5, 1.2)
    t0 = time.perf_counter()
    for _ in range(50):
        _ = vct.ewa_pullback_2d(img256, 4.0, 0.5, 1.2)
    dt = (time.perf_counter() - t0) / 50
    results["ewa_pullback_2d_256x256"] = dict(ms=round(dt * 1000, 3), patches_per_s=round(1.0 / dt, 1))
    print(f"ewa_pullback_2d (256^2): {dt*1000:.3f} ms | {1.0/dt:.1f} patches/s")

    img512 = rng.normal(0, 1, (512, 512)).astype(np.float32)
    _ = vct.greek_column_comb(img512, pixel_size_um=140.0)
    t0 = time.perf_counter()
    for _ in range(20):
        _ = vct.greek_column_comb(img512, pixel_size_um=140.0)
    dt = (time.perf_counter() - t0) / 20
    results["greek_column_comb_512x512"] = dict(ms=round(dt * 1000, 2), sheets_per_s=round(1.0 / dt, 1))
    print(f"greek_column_comb (512^2): {dt*1000:.2f} ms | {1.0/dt:.1f} sheets/s")

    vol_sr = rng.normal(0, 1, (23, 512, 512)).astype(np.float32)
    _ = vct.compute_scatter_relief(vol_sr, env_sig=14.0)
    t0 = time.perf_counter()
    for _ in range(3):
        _ = vct.compute_scatter_relief(vol_sr, env_sig=14.0)
    dt = (time.perf_counter() - t0) / 3
    mbs = (vol_sr.nbytes / 1e6) / dt
    results["scatter_relief_23x512x512"] = dict(ms=round(dt * 1000, 2), MB_per_s=round(mbs, 1))
    print(f"scatter_relief (23x512^2): {dt*1000:.2f} ms | {mbs:.1f} MB/s")

    vol_pr = rng.normal(0, 1, (23, 256, 256)).astype(np.float32)
    _ = vct.phase_rand_3d(vol_pr, seed=1)
    t0 = time.perf_counter()
    for _ in range(10):
        _ = vct.phase_rand_3d(vol_pr, seed=1)
    dt = (time.perf_counter() - t0) / 10
    results["phase_rand_3d_23x256x256"] = dict(ms=round(dt * 1000, 2), vols_per_s=round(1.0 / dt, 1))
    print(f"phase_rand_3d (23x256^2): {dt*1000:.2f} ms | {1.0/dt:.1f} vols/s")

    # 3D cubical homology and Morse bridge cutting on 5-sheet 16-bridge volume (48x96^2)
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

    _ = vct.betti_cubical_3d(bridged)
    t0 = time.perf_counter()
    for _ in range(5):
        _ = vct.betti_cubical_3d(bridged)
    dt = (time.perf_counter() - t0) / 5
    results["betti_cubical_3d_48x96x96"] = dict(ms=round(dt * 1000, 2), vols_per_s=round(1.0 / dt, 1))
    print(f"betti_cubical_3d (48x96^2): {dt*1000:.2f} ms | {1.0/dt:.1f} vols/s")

    _ = vct.morse_bridge_cut_3d(bridged, None)
    t0 = time.perf_counter()
    for _ in range(5):
        _ = vct.morse_bridge_cut_3d(bridged, None)
    dt = (time.perf_counter() - t0) / 5
    results["morse_bridge_cut_3d_48x96x96"] = dict(ms=round(dt * 1000, 2), vols_per_s=round(1.0 / dt, 1))
    print(f"morse_bridge_cut_3d (48x96^2): {dt*1000:.2f} ms | {1.0/dt:.1f} vols/s")

    # Huber-damped Helmholtz de-hazing (128^3 fast streaming deblur + topo_tangent)
    from scipy import ndimage as ndi
    v_hh = np.zeros((128, 128, 128), dtype=np.float32)
    for z0 in range(8, 120, 12):
        v_hh[z0 : z0 + 4, 8:120, 8:120] = 140.0
    v_hh = ndi.gaussian_filter(v_hh, sigma=1.1).astype(np.float32) + rng.normal(0.0, 3.0, (128, 128, 128)).astype(np.float32)
    _ = vct.helmholtz_dehaze_3d(v_hh, mode="deblur", coord="isotropic", blind_scale=False)
    t0 = time.perf_counter()
    for _ in range(5):
        _ = vct.helmholtz_dehaze_3d(v_hh, mode="deblur", coord="isotropic", blind_scale=False)
    dt = (time.perf_counter() - t0) / 5
    mbs = (v_hh.nbytes / 1e6) / dt
    results["helmholtz_dehaze_deblur_128x128x128"] = dict(ms=round(dt * 1000, 2), MB_per_s=round(mbs, 1))
    print(f"helmholtz_dehaze_3d[deblur] (128^3): {dt*1000:.2f} ms | {mbs:.1f} MB/s")

    _ = vct.helmholtz_dehaze_3d(v_hh, mode="topo_tangent", coord="isotropic", blind_scale=False)
    t0 = time.perf_counter()
    for _ in range(3):
        _ = vct.helmholtz_dehaze_3d(v_hh, mode="topo_tangent", coord="isotropic", blind_scale=False)
    dt = (time.perf_counter() - t0) / 3
    mbs = (v_hh.nbytes / 1e6) / dt
    results["helmholtz_dehaze_topo_128x128x128"] = dict(ms=round(dt * 1000, 2), MB_per_s=round(mbs, 1))
    print(f"helmholtz_dehaze_3d[topo_tangent] (128^3): {dt*1000:.2f} ms | {mbs:.1f} MB/s")

    out = Path(__file__).resolve().parent / "benchmark_results.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"SAVED {out}")


if __name__ == "__main__":
    main()
