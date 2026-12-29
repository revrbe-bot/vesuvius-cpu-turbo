"""CT-anchored edge sharpening and exact 3D Hermitian phase-randomized null testing."""
from __future__ import annotations

import ctypes
import math
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy import ndimage as ndi

from ._loader import load_native_lib, native_lib_path, warn_native_fallback

__all__ = ["ct_edgesnap", "phase_rand_3d", "orthnull_chiral"]

_LIB_PATH = native_lib_path(Path(__file__).resolve().parent, "liborthnull_edgesnap")
_LIB: ctypes.CDLL | None = None


def _get_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    lib = load_native_lib(_LIB_PATH, uses_mkl=True)
    lib.vct_ct_edgesnap_f32.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_void_p,
    ]
    lib.vct_ct_edgesnap_f32.restype = ctypes.c_int
    lib.vct_phase_rand_3d_f32.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_uint64, ctypes.c_void_p,
    ]
    lib.vct_phase_rand_3d_f32.restype = ctypes.c_int
    lib.vct_chiral_map_stats_f32.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_float,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.vct_chiral_map_stats_f32.restype = ctypes.c_int
    _LIB = lib
    return lib


def ct_edgesnap(
    p_blur: np.ndarray,
    ct_guide: np.ndarray | None = None,
    *,
    psf_sig: float = 10.0,
    n_rl: int = 14,
    n_shock: int = 14,
    tv_lam: float = 0.04,
    p_floor: float = 0.24,
    p_ceil: float = 0.50,
    snap_strength: float = 0.35,
) -> np.ndarray:
    """Sharpen blurred probability maps via support-gated Richardson-Lucy and shock-TV filtering."""
    p = np.ascontiguousarray(p_blur, dtype=np.float32)
    g = np.ascontiguousarray(ct_guide, dtype=np.float32) if ct_guide is not None else None
    out = np.empty_like(p)
    rc = int(_get_lib().vct_ct_edgesnap_f32(
        p.ctypes.data, g.ctypes.data if g is not None else None,
        p.shape[0], p.shape[1],
        float(psf_sig), int(n_rl), int(n_shock),
        float(tv_lam), float(p_floor), float(p_ceil), float(snap_strength),
        out.ctypes.data,
    ))
    if rc != 0:
        raise RuntimeError(f"vct_ct_edgesnap_f32 failed with status {rc}")
    return out


def _phase_rand_3d_py(v: np.ndarray, seed: int) -> np.ndarray:
    """Exact Hermitian-symmetric 3D phase randomization via NumPy R2C FFT."""
    if v.ndim != 3 or v.shape[0] < 4 or v.shape[1] < 8 or v.shape[2] < 8:
        raise RuntimeError(f"vct_phase_rand_3d_f32 invalid volume shape {v.shape}")
    mu = float(np.mean(v, dtype=np.float64))
    vc = (v - mu).astype(np.float64, copy=False)
    spec = np.fft.rfftn(vc)
    mag = np.abs(spec)
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFFFFFFFFFF)
    noise_spec = np.fft.rfftn(rng.standard_normal(v.shape))
    n_mag = np.abs(noise_spec)
    phase = np.where(n_mag > 1e-12, noise_spec / np.maximum(n_mag, 1e-12), 1.0 + 0.0j)
    # Preserve DC identically (already zero-mean, kept explicit for exactness).
    phase[0, 0, 0] = 1.0 + 0.0j
    rand_spec = mag * phase
    # Enforce real DC; conjugate symmetry across kx=0 and Nyquist follows from real noise_spec.
    rand_spec[0, 0, 0] = spec[0, 0, 0]
    out = np.fft.irfftn(rand_spec, s=v.shape) + mu
    return np.ascontiguousarray(out, dtype=np.float32)


def phase_rand_3d(vol: np.ndarray, *, seed: int = 1) -> np.ndarray:
    """Generate a 3D Fourier-amplitude-matched phase-randomized surrogate volume.

    Falls back to a pure-NumPy Hermitian R2C FFT implementation with a
    ``RuntimeWarning`` if the native C99/OpenMP library is unavailable.
    """
    v = np.ascontiguousarray(vol, dtype=np.float32)
    try:
        lib = _get_lib()
    except (FileNotFoundError, OSError) as exc:
        warn_native_fallback("phase_rand_3d", exc)
        return _phase_rand_3d_py(v, seed=int(seed))
    out = np.empty_like(v)
    rc = int(lib.vct_phase_rand_3d_f32(
        v.ctypes.data, v.shape[0], v.shape[1], v.shape[2],
        int(seed) & 0xFFFFFFFFFFFFFFFF, out.ctypes.data,
    ))
    if rc != 0:
        raise RuntimeError(f"vct_phase_rand_3d_f32 failed with status {rc}")
    return out


def _map_stats_and_nlet(score_map: np.ndarray, um: float) -> dict[str, float]:
    sc = np.ascontiguousarray(score_map, dtype=np.float32)
    H, W = sc.shape
    bp = np.empty((H, W), dtype=np.float32)
    o8 = np.empty(8, dtype=np.float64)
    rc = int(_get_lib().vct_chiral_map_stats_f32(
        sc.ctypes.data, H, W, float(um), bp.ctypes.data, o8.ctypes.data,
    ))
    if rc != 0:
        raise RuntimeError(f"vct_chiral_map_stats_f32 failed with status {rc}")
    band_rat, iso_pa, h_ang, anti_grid, skew, kurt, clust_cv, bstd = [float(x) for x in o8]
    bmed = float(np.median(bp[::2, ::2]))
    bw_bp = ((bp - bmed) / (bstd + 1e-6)) > 1.8
    lab, nl = ndi.label(bw_bp, structure=np.ones((3, 3), dtype=bool))
    if nl > 0:
        cnts = np.bincount(lab.ravel())[1:]
        good = cnts[(cnts >= 4) & (cnts <= 200)]
        n_let = float(len(good))
        max_frac = float(cnts.max() / max(cnts.sum(), 1.0))
    else:
        n_let = 0.0
        max_frac = 1.0
    return dict(
        band_rat=band_rat, iso_pa=iso_pa, h_ang=h_ang, anti_grid=anti_grid,
        skew=skew, kurt=kurt, clust_cv=clust_cv, n_let=n_let, max_frac=max_frac,
    )


def orthnull_chiral(
    vol: np.ndarray,
    op_fn: Callable[[np.ndarray], np.ndarray],
    *,
    um: float = 140.0,
    n_ko: int = 3,
    seed: int = 1,
) -> dict[str, Any]:
    """Compare an operator's spatial statistics against 3D phase-randomized knockoffs."""
    sf = np.asarray(op_fn(vol), dtype=np.float32)
    r = _map_stats_and_nlet(sf, um)
    ks = [
        _map_stats_and_nlet(
            np.asarray(op_fn(phase_rand_3d(vol, seed=seed * 1009 + k + 1)), dtype=np.float32),
            um,
        )
        for k in range(max(1, int(n_ko)))
    ]
    k_sk = float(np.median([x["skew"] for x in ks]))
    k_cv = float(np.median([x["clust_cv"] for x in ks]))
    k_ku = float(np.median([x["kurt"] for x in ks]))
    g1 = r["band_rat"] * min(r["iso_pa"] / 0.45, 1.5)
    g2 = (r["h_ang"] ** 6) * r["anti_grid"] * max(0.0, min((0.60 - r["max_frac"]) / 0.40, 1.0))
    d_skew = r["skew"] - k_sk
    d_cv = r["clust_cv"] - k_cv
    d_kurt = r["kurt"] - k_ku
    sk_term = math.tanh(max(d_skew, 0.0) / 0.6)
    g3 = (
        min(r["n_let"] / 12.0, 1.5)
        * sk_term
        * (0.25 + min(max(d_cv, 0.0) / 0.25, 1.5))
        * (1.0 + 0.08 * min(max(d_kurt, 0.0), 10.0))
    )
    return dict(
        score=float(g1 * g2 * g3),
        g1=g1, g2=g2, g3=g3,
        d_skew=d_skew, d_cv=d_cv, d_kurt=d_kurt,
        band_rat=r["band_rat"], iso_pa=r["iso_pa"], h_ang=r["h_ang"], anti_grid=r["anti_grid"], n_let=r["n_let"],
    )
