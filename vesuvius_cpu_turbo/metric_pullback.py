"""Jacobian-aware anisotropic EWA tangent-plane pullback."""
from __future__ import annotations

import ctypes
import math
from pathlib import Path

import numpy as np

from ._loader import load_native_lib, native_lib_path

__all__ = [
    "ewa_pullback_2d",
    "ewa_pullback_fullfov",
    "ewa_pullback_batch",
    "rk2_field_pullback_ewa",
]

_LIB_PATH = native_lib_path(Path(__file__).resolve().parent, "libmetric_pullback")
_LIB: ctypes.CDLL | None = None


def _get_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    lib = load_native_lib(_LIB_PATH, uses_mkl=False)
    lib.vct_ewa_pullback_2d_f32.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.vct_ewa_pullback_2d_f32.restype = ctypes.c_int
    lib.vct_ewa_pullback_batch_f32.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_float, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.vct_ewa_pullback_batch_f32.restype = ctypes.c_int
    lib.vct_rk2_field_pullback_ewa_f32.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.vct_rk2_field_pullback_ewa_f32.restype = ctypes.c_int
    _LIB = lib
    return lib


def ewa_pullback_2d(
    img: np.ndarray,
    g00: float,
    g01: float,
    g11: float,
    *,
    aa_sigma: float = 0.40,
    use_cubic: bool = True,
    out_hw: tuple[int, int] | None = None,
    zoom: float = 1.0,
) -> np.ndarray:
    """Resample a 2D image using an anisotropic EWA-prefiltered SL(2, R) pullback."""
    src = np.ascontiguousarray(img, dtype=np.float32)
    H, W = src.shape
    oH, oW = out_hw if out_hw is not None else (H, W)
    dst = np.empty((oH, oW), dtype=np.float32)
    rc = int(_get_lib().vct_ewa_pullback_2d_f32(
        src.ctypes.data, H, W, float(g00), float(g01), float(g11),
        oH, oW, float(zoom), float(aa_sigma), 1 if use_cubic else 0, dst.ctypes.data,
    ))
    if rc != 0:
        raise RuntimeError(f"vct_ewa_pullback_2d_f32 failed with status {rc}")
    return dst


def ewa_pullback_fullfov(
    img: np.ndarray,
    g00: float,
    g01: float,
    g11: float,
    *,
    max_up: float = 2.0,
    aa_sigma: float = 0.30,
    use_cubic: bool = True,
) -> tuple[np.ndarray, float]:
    """Perform adaptive full-FOV conformal EWA pullback and return `(image, zoom_factor)`."""
    tr = g00 + g11
    disc = math.sqrt(max((g00 - g11) ** 2 + 4.0 * g01 * g01, 0.0))
    K = math.sqrt((tr + disc) / max(tr - disc, 1e-12))
    z = min(math.sqrt(K), float(max_up))
    H, W = img.shape
    oH = max(H, int(round(H * z)))
    oW = max(W, int(round(W * z)))
    out = ewa_pullback_2d(img, g00, g01, g11, aa_sigma=aa_sigma, use_cubic=use_cubic, out_hw=(oH, oW), zoom=z)
    return out, z


def ewa_pullback_batch(
    patches: np.ndarray,
    g_list: np.ndarray,
    *,
    aa_sigma: float = 0.40,
    use_cubic: bool = True,
) -> np.ndarray:
    """Apply isotropic EWA pullback to a batch of `(K, H, W)` patches with `(K, 3)` metrics."""
    src = np.ascontiguousarray(patches, dtype=np.float32)
    ga = np.ascontiguousarray(g_list, dtype=np.float64).reshape(src.shape[0], 3)
    dst = np.empty_like(src)
    rc = int(_get_lib().vct_ewa_pullback_batch_f32(
        src.ctypes.data, src.shape[0], src.shape[1], src.shape[2],
        ga.ctypes.data, float(aa_sigma), 1 if use_cubic else 0, dst.ctypes.data,
    ))
    if rc != 0:
        raise RuntimeError(f"vct_ewa_pullback_batch_f32 failed with status {rc}")
    return dst


def rk2_field_pullback_ewa(
    img: np.ndarray,
    g00: np.ndarray,
    g01: np.ndarray,
    g11: np.ndarray,
    *,
    n_steps: int = 4,
    aa_sigma: float = 0.35,
    use_cubic: bool = True,
) -> np.ndarray:
    """Apply spatially varying RK2 geodesic pullback with local EWA anti-aliasing."""
    src = np.ascontiguousarray(img, dtype=np.float32)
    a0 = np.ascontiguousarray(g00, dtype=np.float32)
    a1 = np.ascontiguousarray(g01, dtype=np.float32)
    a2 = np.ascontiguousarray(g11, dtype=np.float32)
    dst = np.empty_like(src)
    rc = int(_get_lib().vct_rk2_field_pullback_ewa_f32(
        src.ctypes.data, src.shape[0], src.shape[1],
        a0.ctypes.data, a1.ctypes.data, a2.ctypes.data,
        int(n_steps), float(aa_sigma), 1 if use_cubic else 0, dst.ctypes.data,
    ))
    if rc != 0:
        raise RuntimeError(f"vct_rk2_field_pullback_ewa_f32 failed with status {rc}")
    return dst
