"""Tests for v0.4.0 adoption, integration, fallback, reporting, and halo-count features."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path
from unittest import mock

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import numpy as np
import tifffile
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import vesuvius_cpu_turbo as vct
from vesuvius_cpu_turbo import _loader, helmholtz_dehaze, orthnull_edgesnap, sieve


def _make_bridged_sheets(D: int = 48, H: int = 96, W: int = 96) -> tuple[np.ndarray, np.ndarray]:
    z_centers = [7, 15, 23, 31, 39]
    gt = np.zeros((D, H, W), dtype=np.uint8)
    for zc in z_centers:
        gt[zc - 1 : zc + 2, 4 : H - 4, 4 : W - 4] = 1
    bridged = gt.copy()
    for gi in range(len(z_centers) - 1):
        z0, z1 = z_centers[gi] + 2, z_centers[gi + 1] - 1
        bx = [22, 42, 62, 80][gi]
        for dy, dx in ((0, 0), (-22, -8), (22, 8), (0, -28)):
            yy, xx = int(np.clip(48 + dy, 12, H - 12)), int(np.clip(bx + dx, 12, W - 12))
            bridged[z0:z1, yy : yy + 1, xx : xx + 1] = 1
    return gt, bridged


def _make_paganin_phantom() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(11)
    D, H, W = 48, 64, 64
    gt = np.full((D, H, W), 40.0, dtype=np.float32)
    for z0 in (8, 13, 19, 25):
        gt[z0 : z0 + 3, 4 : H - 4, 4 : W - 4] = 140.0
    mm = np.zeros((D, H, W), dtype=bool)
    mm[34:38, 30:35, 30:35] = True
    gt[mm] = 590.0
    noisy = gt + rng.normal(0.0, 4.0, (D, H, W)).astype(np.float32)
    pag = ndi.gaussian_filter(noisy, sigma=(1.15, 0.70, 0.70)).astype(np.float32)
    return pag, mm


def test_halo_unique_cut_counts() -> None:
    """Verify cut_bridges_volume matches un-tiled mask bit-for-bit and never double-counts halo cuts."""
    D, H, W = 64, 144, 144
    z_centers = [12, 24, 36]
    gt = np.zeros((D, H, W), dtype=np.uint8)
    for zc in z_centers:
        gt[zc - 1 : zc + 2, 4 : H - 4, 4 : W - 4] = 1
    bridged = gt.copy()
    # Place 8 bridges near the x=64, x=128, y=64 tile boundaries so halo=12 overlaps them heavily.
    coords = [
        (0, 62, 62),
        (0, 62, 67),
        (0, 67, 62),
        (0, 67, 67),
        (1, 58, 126),
        (1, 66, 126),
        (1, 30, 62),
        (1, 100, 62),
    ]
    for gi, yy, xx in coords:
        z0, z1 = z_centers[gi] + 2, z_centers[gi + 1] - 1
        bridged[z0:z1, yy : yy + 1, xx : xx + 1] = 1

    with tempfile.TemporaryDirectory() as td:
        mp = Path(td) / "bridged.npy"
        np.save(mp, bridged)
        out_untiled, st_u = vct.cut_bridges_volume(mp, block_size=(128, 256, 256), halo=0)
        out_tiled, st_t = vct.cut_bridges_volume(mp, block_size=(64, 64, 64), halo=12)

    diff = int((out_untiled != out_tiled).sum())
    assert diff == 0, f"Expected bit-identical tiled output, got {diff} differing voxels"
    assert st_u["n_unique_cut_components"] == 8, f"Expected 8 unique untiled cuts, got {st_u}"
    assert st_t["n_unique_cut_components"] == 8, f"Expected 8 unique tiled cuts, got {st_t}"
    assert st_t["n_accepted"] == 8, f"n_accepted still double-counted! {st_t}"
    assert st_t["n_block_cuts_with_halo"] > st_t["n_unique_cut_components"], (
        f"Expected test geometry to trigger halo overlap (>8), got {st_t['n_block_cuts_with_halo']}"
    )
    print(
        f"  [PASS] halo_unique_cut_counts: diff_vox=0, unique={st_t['n_unique_cut_components']}, "
        f"n_accepted={st_t['n_accepted']}, block_sum_with_halo={st_t['n_block_cuts_with_halo']}"
    )


def test_pure_python_fallbacks() -> None:
    """Verify mocked missing native libs trigger warned NumPy/SciPy fallbacks matching native results."""
    pag, mm = _make_paganin_phantom()
    rng = np.random.default_rng(19)
    noise = rng.normal(0.0, 1.0, (32, 48, 48)).astype(np.float32)
    slab_u8 = np.clip(rng.normal(128.0, 28.0, (17, 512, 512)), 1, 255).astype(np.uint8)
    pr_vol = rng.normal(0.0, 1.0, (17, 64, 64)).astype(np.float32)

    # Capture native reference outputs first
    nat_deb, nat_meta = vct.helmholtz_dehaze_3d(pag, mode="deblur", coord="slab", blind_scale=True, return_meta=True)
    nat_w = vct.wiener_iso_3d(pag, alpha=1.17, lam=0.005)
    nat_sv = vct.ct_sieve_u8(slab_u8, tile=256, step=256)

    orig_hh_lib, orig_sv_lib, orig_on_lib = helmholtz_dehaze._LIB, sieve._LIB, orthnull_edgesnap._LIB
    try:
        helmholtz_dehaze._LIB = None
        sieve._LIB = None
        orthnull_edgesnap._LIB = None
        _loader.reset_fallback_warnings()

        with (
            mock.patch.object(helmholtz_dehaze, "load_native_lib", side_effect=FileNotFoundError("mock missing lib")),
            mock.patch.object(sieve, "load_native_lib", side_effect=FileNotFoundError("mock missing lib")),
            mock.patch.object(orthnull_edgesnap, "load_native_lib", side_effect=FileNotFoundError("mock missing lib")),
            warnings.catch_warnings(record=True) as caught,
        ):
            warnings.simplefilter("always")

            fb_n, fb_mn = vct.helmholtz_dehaze_3d(noise, mode="deblur", coord="isotropic", blind_scale=True, return_meta=True)
            assert fb_mn["applied_scale"] == 0.0 and float(np.max(np.abs(fb_n - noise))) == 0.0
            assert fb_mn["backend"] == "numpy_fallback"

            fb_deb, fb_meta = vct.helmholtz_dehaze_3d(pag, mode="deblur", coord="slab", blind_scale=True, return_meta=True)
            assert fb_meta["backend"] == "numpy_fallback"
            assert abs(fb_meta["dc_ratio"] - 1.0) < 1e-5
            max_hh_diff = float(np.max(np.abs(fb_deb - nat_deb)))
            assert max_hh_diff < 1e-3, f"helmholtz deblur fallback diverged: {max_hh_diff}"
            assert abs(fb_meta["sigma_z"] - nat_meta["sigma_z"]) < 1e-4

            # topo_tangent must raise a clear actionable error when native lib is absent
            try:
                vct.helmholtz_dehaze_3d(pag, mode="topo_tangent", coord="slab")
            except RuntimeError as exc:
                assert "build_native.py" in str(exc)
            else:
                raise AssertionError("Expected RuntimeError for topo_tangent without native library")

            fb_w = vct.wiener_iso_3d(pag, alpha=1.17, lam=0.005)
            max_w_diff = float(np.max(np.abs(fb_w - nat_w)))
            assert max_w_diff < 1e-2, f"wiener fallback diverged: {max_w_diff}"

            fb_sv = vct.ct_sieve_u8(slab_u8, tile=256, step=256)
            max_sv_diff = float(np.max(np.abs(fb_sv["features"] - nat_sv["features"])))
            assert max_sv_diff < 1e-3, f"ct_sieve_u8 fallback diverged: {max_sv_diff}"

            fb_pr = vct.phase_rand_3d(pr_vol, seed=7)
            psd_a = np.abs(np.fft.fftn(pr_vol)) ** 2
            psd_b = np.abs(np.fft.fftn(fb_pr)) ** 2
            rel_err = float(np.max(np.abs(psd_a - psd_b)) / (np.max(psd_a) + 1e-12))
            assert rel_err < 1e-5, f"phase_rand_3d fallback PSD mismatch: {rel_err}"

            warn_msgs = [str(w.message) for w in caught if issubclass(w.category, RuntimeWarning)]
            assert any("helmholtz_dehaze_3d[deblur]" in m for m in warn_msgs)
            assert any("ct_sieve_u8" in m for m in warn_msgs)
            assert any("phase_rand_3d" in m for m in warn_msgs)
    finally:
        helmholtz_dehaze._LIB = orig_hh_lib
        sieve._LIB = orig_sv_lib
        orthnull_edgesnap._LIB = orig_on_lib
        _loader.reset_fallback_warnings()

    # Subprocess import test with _native directory completely removed in a temp copy
    with tempfile.TemporaryDirectory() as td:
        tmp_pkg = Path(td) / "vesuvius_cpu_turbo"
        shutil.copytree(
            ROOT / "vesuvius_cpu_turbo",
            tmp_pkg,
            ignore=shutil.ignore_patterns("_native", "__pycache__", "*.pyc"),
        )
        code = (
            "import warnings, numpy as np, vesuvius_cpu_turbo as vct; "
            "assert vct.__version__ == '0.4.0'; "
            "w = warnings.catch_warnings(record=True); "
            "msgs = w.__enter__(); warnings.simplefilter('always'); "
            "v = np.random.default_rng(1).normal(0, 1, (16, 32, 32)).astype(np.float32); "
            "o, m = vct.helmholtz_dehaze_3d(v, mode='deblur', coord='isotropic', return_meta=True); "
            "p = vct.phase_rand_3d(v, seed=3); "
            "s = np.clip(np.random.default_rng(2).normal(128, 25, (9, 256, 256)), 1, 255).astype(np.uint8); "
            "sv = vct.ct_sieve_u8(s, tile=256, step=256); "
            "w.__exit__(None, None, None); "
            "assert m['backend'] == 'numpy_fallback' and p.shape == v.shape and sv['n_tiles'] == 1; "
            "print('CLEAN_NO_NATIVE_OK', len(msgs))"
        )
        r = subprocess.run([sys.executable, "-c", code], cwd=td, capture_output=True, text=True)
        assert r.returncode == 0 and "CLEAN_NO_NATIVE_OK" in r.stdout, f"No-native import failed: {r.stdout}\n{r.stderr}"

    print(
        f"  [PASS] pure_python_fallbacks: hh_diff={max_hh_diff:.2e}, wiener_diff={max_w_diff:.2e}, "
        f"sieve_diff={max_sv_diff:.2e}, pr_psd_err={rel_err:.2e}, no_native_subprocess=OK"
    )


def test_villa_adapter_and_report() -> None:
    """Verify villa_adapter (3 entrypoints), quality_report formats, and new CLI subcommands."""
    try:
        import zarr  # type: ignore  # noqa: F401
        ext = ".zarr"
    except ImportError:
        ext = ".tif"

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        gt, bridged = _make_bridged_sheets()
        mask_in = td_p / f"mask_in{ext}"
        mask_out = td_p / f"mask_out{ext}"
        vct.save_volume(bridged, mask_in, chunks=(24, 48, 48))

        post = vct.postprocess_villa_surface(mask_in, prob_path=None, output_path=mask_out, return_volume=True)
        assert mask_out.exists()
        assert post["stats"]["betti_after"][:3] == (5, 0, 0)
        assert post["stats"]["n_unique_cut_components"] == 16
        codes = {d["code"] for d in post["report"]["diagnoses"]}
        assert "no_prob_guidance" in codes

        # Verify JSON/text/markdown formatters + gt_mask scoring
        rep = vct.quality_report(
            mask_before=bridged,
            mask_after=post["mask"],
            gt_mask=gt,
            cut_stats=post["stats"],
            field_used=False,
        )
        assert rep["topology"]["sdice"] > 0.99 and rep["topology"]["topo_score"] == 1.0
        parsed = json.loads(vct.report_to_json(rep))
        assert parsed["topology"]["voxels_cut"] == 16
        assert "Betti" in vct.format_report_text(rep)
        assert "| Betti" in vct.format_report_markdown(rep)

        # Mineral overshoot + slab advisory diagnoses
        pag, mm = _make_paganin_phantom()
        wiener = vct.wiener_iso_3d(pag, alpha=1.17, lam=0.005)
        rep_w = vct.quality_report(
            vol_before=pag,
            vol_after=wiener,
            dehaze_meta={"mode": "deblur", "coord": "slab", "sigma_z": 0.12, "applied_scale": 1.0, "dc_ratio": 1.0},
            mineral_mask=mm,
            mineral_baseline=590.0,
            has_tifxyz=False,
        )
        w_codes = {d["code"] for d in rep_w["diagnoses"]}
        assert "mineral_overshoot_warning" in w_codes and "slab_coord_advisory" in w_codes

        # Synthetic undulating scroll + VC3D .tifxyz directory
        rng = np.random.default_rng(7)
        D, H, W = 40, 128, 128
        yy, xx = np.meshgrid(np.arange(H, dtype=np.float32), np.arange(W, dtype=np.float32), indexing="ij")
        z_surf = 20.0 + 1.5 * np.sin(xx / 24.0) + np.where(xx >= 64.0, 2.5, 0.0)
        z_grid = np.arange(D, dtype=np.float32)[:, None, None]
        vol = (120.0 * np.exp(-0.5 * ((z_grid - z_surf[None]) / 2.2) ** 2) + rng.normal(0.0, 2.0, (D, H, W))).astype(np.float32)
        vol_path = td_p / f"scroll{ext}"
        vct.save_volume(vol, vol_path, chunks=(16, 64, 64))

        txd = td_p / "seg.tifxyz"
        txd.mkdir()
        tifffile.imwrite(txd / "x.tif", xx.astype(np.float32), compression=None)
        tifffile.imwrite(txd / "y.tif", yy.astype(np.float32), compression=None)
        tifffile.imwrite(txd / "z.tif", np.full((H, W), 20.0, dtype=np.float32), compression=None)
        (txd / "meta.json").write_text(json.dumps({"scale": [1.0, 1.0]}), encoding="utf-8")

        survey = vct.survey_villa_segment(vol_path, txd)
        assert survey["metric"] is not None and abs(survey["metric"]["k50"] - 1.0) < 0.05
        assert "sigma_z" in survey and "cliff_frac" in survey

        prep_out = td_p / f"prep{ext}"
        prep = vct.preprocess_villa_slab(vol_path, tifxyz_dir=txd, output_path=prep_out, mode="deblur", coord="slab")
        assert prep_out.exists() and prep["volume"].shape == (33, H, W)
        assert abs(prep["dehaze_meta"]["dc_ratio"] - 1.0) < 1e-5

        # Ensure CLI keeps report, postprocess, preprocess (and has no `audit` subcommand)
        from vesuvius_cpu_turbo.cli import build_parser
        parser_help = build_parser().format_help()
        assert "audit" not in parser_help.split("positional arguments:")[-1].split("options:")[0]

        cli_post = td_p / f"cli_post{ext}"
        cli_rep = td_p / "report.md"
        for args in (
            ["postprocess", str(mask_in), "-o", str(cli_post), "--format", "json"],
            ["preprocess", str(vol_path), "--tifxyz-dir", str(txd), "--format", "text"],
            ["report", "--mask-before", str(mask_in), "--mask-after", str(cli_post), "--no-field-used", "--format", "markdown", "-o", str(cli_rep)],
        ):
            r = subprocess.run([sys.executable, "-m", "vesuvius_cpu_turbo", *args], cwd=str(ROOT), capture_output=True, text=True)
            assert r.returncode == 0, f"CLI failed for {args}: {r.stdout}\n{r.stderr}"
        assert cli_rep.exists() and "no_prob_guidance" in cli_rep.read_text(encoding="utf-8")

    print("  [PASS] villa_adapter_and_report: 3 adapters + report formats + 3 new CLI commands (no audit overlap) OK")


def test_examples_and_notebook() -> None:
    """Smoke-run examples/01..04 and execute every code cell of morse_bridge_live_demo.ipynb."""
    for name in (
        "01_cut_bridges_quickstart.py",
        "02_helmholtz_dehaze_quickstart.py",
        "03_heal_tifxyz_zarr_pipeline.py",
        "04_reproduce_public_benchmarks.py",
    ):
        script = ROOT / "examples" / name
        r = subprocess.run([sys.executable, str(script)], cwd=str(ROOT), capture_output=True, text=True)
        assert r.returncode == 0, f"Example {name} failed: {r.stdout}\n{r.stderr}"

    nb_path = ROOT / "examples" / "morse_bridge_live_demo.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb.get("nbformat") == 4 and isinstance(nb.get("cells"), list)
    ns: dict = {}
    n_code = 0
    old_cwd = os.getcwd()
    try:
        os.chdir(str(ROOT / "examples"))
        for cell in nb["cells"]:
            if cell.get("cell_type") == "code":
                src = "".join(cell["source"])
                exec(compile(src, f"{nb_path.name}#cell{n_code}", "exec"), ns)
                n_code += 1
    finally:
        os.chdir(old_cwd)
    assert n_code >= 4 and ns.get("diff_vox") == 0
    print(f"  [PASS] examples_and_notebook: 4/4 scripts OK, notebook {n_code} code cells OK")


def main() -> None:
    print("=== vesuvius-cpu-turbo v0.4.0 feature test suite ===")
    test_halo_unique_cut_counts()
    test_pure_python_fallbacks()
    test_villa_adapter_and_report()
    test_examples_and_notebook()
    print("ALL_V040_TESTS_PASS")


if __name__ == "__main__":
    main()
