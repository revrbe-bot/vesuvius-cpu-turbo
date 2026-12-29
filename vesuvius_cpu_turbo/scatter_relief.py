"""Polarity- and gain-invariant 2nd-order analytic Morlet scattering and 3D relief tensor."""
from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Any

import numpy as np

from ._loader import load_native_lib, native_lib_path

__all__ = ["compute_scatter_relief", "box3_smooth"]

_LIB_PATH = native_lib_path(Path(__file__).resolve().parent, "libscatter_relief")
_LIB: ctypes.CDLL | None = None

CHANNEL_NAMES = (
    "st_u_ncurv", "st_hp_ncurv", "st_u_ipr3d", "st_hp_etr",
    "sc_s1_lo", "sc_s1_hi", "sc_cv_lo", "sc_cv_hi",
    "d2hi_logrms", "u_auto95", "hp_auto95",
)


def _get_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    lib = load_native_lib(_LIB_PATH, uses_mkl=True)
    lib.vct_scatter_relief_f32.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_float,
    ] + [ctypes.c_void_p] * 11
    lib.vct_scatter_relief_f32.restype = ctypes.c_int
    lib.vct_box3_smooth_f32.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_float,
    ]
    lib.vct_box3_smooth_f32.restype = ctypes.c_int
    _LIB = lib
    return lib


def _mad_norm_f32(slab: np.ndarray) -> np.ndarray:
    v = np.asarray(slab, dtype=np.float32)
    sub = v[:, ::4, ::4] if min(v.shape[1], v.shape[2]) >= 128 else v
    nz = sub[sub != 0] if slab.dtype == np.uint8 else sub.ravel()
    sample = nz if nz.size >= 64 else sub.ravel()
    med = float(np.median(sample))
    mad = float(np.median(np.abs(sample - med))) * 1.4826 + 1e-5
    return np.ascontiguousarray((v - med) / mad, dtype=np.float32)


def box3_smooth(img: np.ndarray, sigma: float) -> np.ndarray:
    """Apply fast 3-pass box smoothing approximating a Gaussian kernel of width `sigma`."""
    arr = np.ascontiguousarray(img, dtype=np.float32)
    out = np.empty_like(arr)
    rc = int(_get_lib().vct_box3_smooth_f32(arr.ctypes.data, out.ctypes.data, arr.shape[0], arr.shape[1], float(sigma)))
    if rc != 0:
        raise RuntimeError(f"vct_box3_smooth_f32 failed with status {rc}")
    return out


def compute_scatter_relief(
    slab: np.ndarray,
    *,
    hp_sig: float = 24.0,
    env_sig: float = 4.5,
    soft_clamp: float = 6.0,
) -> dict[str, Any]:
    """Compute 11 polarity- and scale-invariant 3D structure-tensor and scattering channels."""
    arr = np.asarray(slab)
    if arr.ndim != 3 or arr.shape[0] < 11 or arr.shape[0] > 64:
        raise ValueError(f"Expected 3D slab with 11 <= D <= 64, got {arr.shape}")
    D, H, W = arr.shape
    vn = _mad_norm_f32(arr)
    outs = [np.empty((H, W), dtype=np.float32) for _ in CHANNEL_NAMES]
    rc = int(_get_lib().vct_scatter_relief_f32(
        vn.ctypes.data, D, H, W,
        float(hp_sig), float(env_sig), float(soft_clamp),
        *[o.ctypes.data for o in outs],
    ))
    if rc != 0:
        raise RuntimeError(f"vct_scatter_relief_f32 failed with status {rc}")
    return dict(zip(CHANNEL_NAMES, outs))
