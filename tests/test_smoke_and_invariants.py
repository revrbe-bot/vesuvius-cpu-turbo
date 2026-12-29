"""Standalone test suite for `vesuvius-cpu-turbo`.

Tests all 9 native AVX2/oneMKL modules on synthetic inputs with zero external datasets,
zero GPU usage, and strict invariance and null-control checks.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import numpy as np
import tifffile

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import vesuvius_cpu_turbo as vct


def test_stream_metric() -> None:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        H, W = 256, 512
        yy, xx = np.meshgrid(np.arange(H, dtype=np.float32), np.arange(W, dtype=np.float32), indexing="ij")
        tifffile.imwrite(p / "x.tif", (xx * 8.0 + 100.0).astype(np.float32), compression=None)
        tifffile.imwrite(p / "y.tif", (yy * 8.0 + 100.0).astype(np.float32), compression=None)
        tifffile.imwrite(p / "z.tif", np.full((H, W), 500.0, dtype=np.float32), compression=None)
        (p / "meta.json").write_text(json.dumps({"scale": [0.125, 0.125]}), encoding="utf-8")
        res = vct.stream_tifxyz_metric(p, step_vox_um=8.64)
        k50 = float(res["k50"])
        area = float(res["tot_area_cm2"])
        expected_cm2 = (H * 8.0) * (W * 8.0) * (8.64e-4 ** 2)
        assert abs(k50 - 1.0) < 0.02, f"Expected k50 ~ 1.0, got {k50}"
        assert 0.85 * expected_cm2 <= area <= 1.15 * expected_cm2, f"Area mismatch: {area} vs {expected_cm2}"
        print(f"  [PASS] stream_metric: k50={k50:.4f}, area_cm2={area:.3f} (expected ~{expected_cm2:.3f})")


def test_metric_pullback() -> None:
    rng = np.random.default_rng(1)
    yy, xx = np.meshgrid(np.arange(256), np.arange(256), indexing="ij")
    img = (np.sin(xx * 0.2) * np.cos(yy * 0.2) + rng.normal(0, 0.05, (256, 256))).astype(np.float32)
    out = vct.ewa_pullback_2d(img, 4.0, 0.0, 1.0, aa_sigma=0.35, use_cubic=True)
    assert out.shape == (256, 256) and np.all(np.isfinite(out))
    out_ff, zoom = vct.ewa_pullback_fullfov(img, 4.0, 0.0, 1.0, max_up=2.0)
    assert np.all(np.isfinite(out_ff)) and zoom >= 1.0
    print(f"  [PASS] metric_pullback: shape={out.shape}, fullfov={out_ff.shape}, zoom={zoom:.2f}")


def test_fresnel_and_geoseam() -> None:
    rng = np.random.default_rng(2)
    D, H, W = 33, 192, 192
    z_idx = np.arange(D, dtype=np.float32)[:, None, None]
    _, xx = np.meshgrid(np.arange(H, dtype=np.float32), np.arange(W, dtype=np.float32), indexing="ij")
    z_true = 16.0 + 1.5 * np.sin(xx / 28.0) + np.where(xx >= 96.0, 2.5, 0.0)
    vol = (120.0 * np.exp(-0.5 * ((z_idx - z_true[None]) / 2.2) ** 2) + rng.normal(0, 2.0, (D, H, W))).astype(np.float32)

    fr = vct.fresnel_surface_lock(vol, return_healed_mid=True)
    assert np.all(np.isfinite(fr["z_star"])) and np.all(np.isfinite(fr["healed_mid"]))

    geo = vct.geoseam_heal_3d(vol, use_chiral=True, return_healed_mid=True)
    assert np.all(np.isfinite(geo["z_star"])) and np.all(np.isfinite(geo["healed_mid"]))
    resl = vct.reslice_cubic(vol, geo["z_peak"], full_slab=True)
    assert resl.shape == vol.shape and np.all(np.isfinite(resl))
    print(f"  [PASS] fresnel_lock & geoseam_heal: cliff_frac={geo['cliff_frac']:.4f}, reslice={resl.shape}")


def test_orthnull_and_edgesnap() -> None:
    rng = np.random.default_rng(3)
    vol = rng.normal(0.0, 1.0, (17, 64, 64)).astype(np.float32)
    pr = vct.phase_rand_3d(vol, seed=7)
    psd_a = np.abs(np.fft.fftn(vol)) ** 2
    psd_b = np.abs(np.fft.fftn(pr)) ** 2
    rel_err = float(np.max(np.abs(psd_a - psd_b)) / (np.max(psd_a) + 1e-12))
    assert rel_err < 1e-5, f"3D Hermitian PSD mismatch: {rel_err}"

    blank = np.zeros((128, 128), dtype=np.float32)
    guide = rng.normal(0.0, 1.0, (128, 128)).astype(np.float32)
    snapped = vct.ct_edgesnap(blank, guide, psf_sig=10.0, n_rl=14, n_shock=14)
    max_d = float(np.max(np.abs(snapped - blank)))
    assert max_d == 0.0, f"Non-zero drift on blank input: {max_d}"
    print(f"  [PASS] orthnull_edgesnap: max_PSD_rel_err={rel_err:.2e}, blank_drift={max_d:.2e}")


def test_greek_comb() -> None:
    rng = np.random.default_rng(4)
    noise = rng.normal(0.0, 1.0, (512, 512)).astype(np.float32)
    r_null = vct.greek_column_comb(noise, pixel_size_um=140.0)
    assert not r_null["detected"], f"False positive on noise: {r_null}"
    yy, xx = np.meshgrid(np.arange(512, dtype=np.float32), np.arange(512, dtype=np.float32), indexing="ij")
    line_mask = (np.sin(2.0 * np.pi * yy / 25.0) > 0.35).astype(np.float32)
    letter_mod = 0.5 + 0.5 * (np.sin(2.0 * np.pi * xx / 18.0) > 0.0).astype(np.float32)
    r_sig = vct.greek_column_comb(noise + 2.0 * line_mask * letter_mod, pixel_size_um=140.0)
    assert r_sig["detected"] and r_sig["z_joint"] > r_null["z_joint"] + 2.0
    print(
        f"  [PASS] greek_comb: null_det={r_null['detected']} (z={r_null['z_joint']:.2f}), "
        f"sig_z={r_sig['z_joint']:.2f} (det={r_sig['detected']})"
    )


def test_scatter_relief_invariances() -> None:
    rng = np.random.default_rng(5)
    vol = rng.normal(0.0, 1.0, (23, 128, 128)).astype(np.float32)
    a = vct.compute_scatter_relief(vol, env_sig=14.0)
    b = vct.compute_scatter_relief(-vol, env_sig=14.0)
    c = vct.compute_scatter_relief(vol * 1000.0, env_sig=14.0)
    assert len(a) == 11
    max_pol = max(float(np.max(np.abs(a[k] - b[k]))) for k in a)
    max_gain = max(float(np.max(np.abs(a[k] - c[k]))) for k in a)
    assert max_pol < 1e-6, f"Polarity invariance violated: {max_pol}"
    assert max_gain < 1e-3, f"Gain invariance violated: {max_gain}"
    assert all(np.all(np.isfinite(a[k])) for k in a)
    print(f"  [PASS] scatter_relief: 11 ch finite, max_pol_err={max_pol:.2e}, max_1000x_gain_err={max_gain:.2e}")


def test_sieve() -> None:
    rng = np.random.default_rng(6)
    slab = np.clip(rng.normal(128.0, 28.0, (17, 512, 512)), 1, 255).astype(np.uint8)
    sv = vct.ct_sieve_u8(slab, tile=256, step=256)
    assert sv["n_tiles"] == 4 and sv["features"].shape == (2, 2, 10)
    assert np.all(np.isfinite(sv["features"]))
    imgs = rng.integers(1, 255, size=(8, 128, 128), dtype=np.uint8)
    gt = vct.sheet_gate_batch_u8(imgs)
    assert gt.shape == (8, 8) and np.all(np.isfinite(gt))
    q = vct.conformal_lower_q(np.linspace(0.0, 1.0, 50), alpha=0.05)
    assert np.isfinite(q)
    print(f"  [PASS] sieve: n_tiles={sv['n_tiles']}, gate={gt.shape}, conformal_q={q:.3f}")


def test_morse_bridge() -> None:
    # 1. Exact cubical homology on hollow closed shell -> (b0=1, b1=0, b2=1, chi=2)
    shell = np.zeros((16, 16, 16), dtype=np.uint8)
    shell[3:13, 3:13, 3:13] = 1
    shell[5:11, 5:11, 5:11] = 0
    b_shell = vct.betti_cubical_3d(shell)
    assert b_shell == (1, 0, 1, 2), f"Expected hollow shell (1,0,1,2), got {b_shell}"

    # 2. Clean 5-sheet stack -> zero false cuts
    D, H, W = 48, 96, 96
    z_centers = [7, 15, 23, 31, 39]
    gt = np.zeros((D, H, W), dtype=np.uint8)
    for zc in z_centers:
        gt[zc - 1 : zc + 2, 4 : H - 4, 4 : W - 4] = 1
    clean_out, clean_st = vct.morse_bridge_cut_3d(gt, None)
    assert clean_st["n_voxels_cut"] == 0, f"Unexpected cuts on clean sheets: {clean_st}"
    assert np.array_equal(clean_out, gt)

    # 3. Five sheets fused by 16 inter-sheet bridges -> exact separation
    bridged = gt.copy()
    for gi in range(len(z_centers) - 1):
        z0, z1 = z_centers[gi] + 2, z_centers[gi + 1] - 1
        bx = [22, 42, 62, 80][gi]
        for dy, dx in ((0, 0), (-22, -8), (22, 8), (0, -28)):
            yy, xx = int(np.clip(48 + dy, 12, H - 12)), int(np.clip(bx + dx, 12, W - 12))
            bridged[z0:z1, yy : yy + 1, xx : xx + 1] = 1
    m_bef = vct.surface_metrics_3d(gt, bridged, tau=1.5)
    healed, st = vct.morse_bridge_cut_3d(bridged, None)
    m_aft = vct.surface_metrics_3d(gt, healed, tau=1.5)
    assert m_aft["betti_pred"][:3] == (5, 0, 0), f"Expected (5,0,0), got {m_aft['betti_pred']}"
    assert abs(m_aft["topo_score"] - 1.0) < 1e-6
    assert m_aft["total"] > 0.95 and m_aft["total"] > m_bef["total"] + 0.30
    print(
        f"  [PASS] morse_bridge: shell={b_shell}, clean_cuts=0, "
        f"total={m_bef['total']:.4f}->{m_aft['total']:.4f}, topo=1.0000, cuts={st['n_voxels_cut']}"
    )


def main() -> None:
    print("=== vesuvius-cpu-turbo test suite ===")
    test_stream_metric()
    test_metric_pullback()
    test_fresnel_and_geoseam()
    test_orthnull_and_edgesnap()
    test_greek_comb()
    test_scatter_relief_invariances()
    test_sieve()
    test_morse_bridge()
    print("ALL_8_SUITES_PASS")


if __name__ == "__main__":
    main()
