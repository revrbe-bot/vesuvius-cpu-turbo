"""Rotation-invariant periodic column and text-line comb detector."""
from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage as ndi

from ._loader import load_native_lib, native_lib_path

__all__ = ["greek_column_comb", "exact_bessel_k1_threshold"]

_LIB_PATH = native_lib_path(Path(__file__).resolve().parent, "libgreek_comb")
_LIB: ctypes.CDLL | None = None


def _get_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    lib = load_native_lib(_LIB_PATH, uses_mkl=True)
    lib.vct_greek_column_comb_f32.argtypes = [
        ctypes.c_void_p, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_int, ctypes.c_float, ctypes.c_float,
        ctypes.c_void_p,
    ]
    lib.vct_greek_column_comb_f32.restype = ctypes.c_int
    _LIB = lib
    return lib


def exact_bessel_k1_threshold(m_eff: float, alpha_null: float = 0.001, safety: float = 1.28) -> float:
    """Compute the closed-form Bessel-K1 extreme-value null threshold."""
    from scipy.special import kn

    lo, hi = 1.0, 6.5
    target = alpha_null / max(m_eff, 1.0)
    for _ in range(44):
        mid = 0.5 * (lo + hi)
        x = 2.0 * mid * mid
        p_cell = 0.25 * x * float(kn(1, x))
        if p_cell > target:
            lo = mid
        else:
            hi = mid
    return hi * safety


def greek_column_comb(
    field: np.ndarray,
    *,
    pixel_size_um: float = 9.362,
    pitch_range_mm: tuple[float, float] = (1.8, 8.0),
    n_angles: int = 72,
    alpha_null: float = 0.001,
    safety_mult: float = 1.28,
    work_px_mm: float = 0.14,
) -> dict[str, Any]:
    """Detect periodic text-line and column structure in a 2D sheet or ink-score field."""
    f = np.asarray(field, dtype=np.float32)
    if f.ndim != 2 or min(f.shape) < 32:
        raise ValueError(f"Expected 2D array (>= 32x32), got {f.shape}")
    scale = (float(pixel_size_um) / 1000.0) / float(work_px_mm)
    if scale < 0.85:
        sig_aa = max(0.55, 0.50 / max(scale, 1e-3))
        fs = ndi.gaussian_filter(f, sig_aa)
        H1 = max(64, int(round(f.shape[0] * scale)))
        W1 = max(64, int(round(f.shape[1] * scale)))
        w = ndi.zoom(fs, (H1 / f.shape[0], W1 / f.shape[1]), order=1).astype(np.float32)
        eff_mm = (f.shape[0] * float(pixel_size_um) / 1000.0) / H1
    else:
        w = np.ascontiguousarray(f, dtype=np.float32)
        eff_mm = float(pixel_size_um) / 1000.0

    H, W = w.shape
    L = min(H, W)
    sy = (H - L) // 2
    sx = (W - L) // 2
    sq = np.ascontiguousarray(w[sy : sy + L, sx : sx + L], dtype=np.float32)
    out = np.empty(10, dtype=np.float64)
    rc = int(_get_lib().vct_greek_column_comb_f32(
        sq.ctypes.data, int(L),
        float(eff_mm), float(pitch_range_mm[0]), float(pitch_range_mm[1]),
        int(n_angles), float(alpha_null), float(safety_mult),
        out.ctypes.data,
    ))
    if rc != 0:
        raise RuntimeError(f"vct_greek_column_comb_f32 failed with status {rc}")
    z_joint = float(out[0])
    thr_joint = float(out[3])
    return dict(
        z_joint=z_joint,
        z_mean=float(out[1]),
        z_mod=float(out[2]),
        thr_joint=thr_joint,
        detected=bool(z_joint > thr_joint),
        meta=dict(
            angle_deg=float(out[4]),
            pitch_mm=float(out[5]),
            cp_pm=float(out[6]),
            cp_lr=float(out[7]),
            stripe_rat=float(out[8]),
            comb2=float(out[9]),
        ),
    )
