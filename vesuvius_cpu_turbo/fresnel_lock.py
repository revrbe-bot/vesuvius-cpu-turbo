"""Fresnel surface-lock, cubic B-spline reslicing, and low-frequency gain equalization."""
from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Any

import numpy as np

from ._loader import load_native_lib, native_lib_path

__all__ = ["fresnel_surface_lock", "reslice_cubic", "heal_seam_gain"]

_LIB_PATH = native_lib_path(Path(__file__).resolve().parent, "libfresnel_lock")
_LIB: ctypes.CDLL | None = None


def _get_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    lib = load_native_lib(_LIB_PATH, uses_mkl=False)
    lib.vct_fresnel_surface_lock_f32.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_int, ctypes.c_int, ctypes.c_float,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.vct_fresnel_surface_lock_f32.restype = ctypes.c_int
    lib.vct_reslice_cubic_f32.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.vct_reslice_cubic_f32.restype = ctypes.c_int
    lib.vct_heal_seam_gain_f32.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_float,
        ctypes.c_void_p,
    ]
    lib.vct_heal_seam_gain_f32.restype = ctypes.c_int
    _LIB = lib
    return lib


def fresnel_surface_lock(
    vol: np.ndarray,
    *,
    anchor_w: float = 0.015,
    lam: float = 0.45,
    cap: float = 5.0,
    ds: int = 4,
    z_margin: int = 3,
    ref_z: float | None = None,
    return_healed_mid: bool = False,
    sig_lf: float = 48.0,
) -> dict[str, Any]:
    """Estimate sub-voxel sheet depth using a self-calibrated Fresnel profile and separable DP."""
    arr = np.ascontiguousarray(vol, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[0] < 9 or arr.shape[0] > 64:
        raise ValueError(f"Expected 3D slab with 9 <= D <= 64, got {arr.shape}")
    D, H, W = arr.shape
    if ref_z is None:
        ref_z = 0.5 * (D - 1)
    z_out = np.empty((H, W), dtype=np.float32)
    conf_out = np.empty((H, W), dtype=np.float32)
    seam_out = np.empty((H, W), dtype=np.uint8)
    rc = int(_get_lib().vct_fresnel_surface_lock_f32(
        arr.ctypes.data, D, H, W,
        float(anchor_w), float(lam), float(cap),
        int(ds), int(z_margin), float(ref_z),
        z_out.ctypes.data, conf_out.ctypes.data, seam_out.ctypes.data,
    ))
    if rc != 0:
        raise RuntimeError(f"vct_fresnel_surface_lock_f32 failed with status {rc}")
    out: dict[str, Any] = dict(z_star=z_out, conf=conf_out, seam_mask=seam_out.astype(bool))
    if return_healed_mid:
        mid = reslice_cubic(arr, z_out, full_slab=False)
        valid = arr[D // 2] > 0
        out["focused_mid"] = mid
        out["healed_mid"] = heal_seam_gain(mid, valid, sig_lf=sig_lf)
    return out


def reslice_cubic(vol: np.ndarray, z_star: np.ndarray, *, full_slab: bool = False) -> np.ndarray:
    """Reslice a 3D slab along depth map `z_star` using Catmull-Rom cubic interpolation."""
    arr = np.ascontiguousarray(vol, dtype=np.float32)
    zf = np.ascontiguousarray(z_star, dtype=np.float32)
    D, H, W = arr.shape
    out_d = D if full_slab else 1
    out = np.empty((out_d, H, W), dtype=np.float32)
    rc = int(_get_lib().vct_reslice_cubic_f32(
        arr.ctypes.data, zf.ctypes.data, D, H, W, out_d, out.ctypes.data
    ))
    if rc != 0:
        raise RuntimeError(f"vct_reslice_cubic_f32 failed with status {rc}")
    return out if full_slab else out[0]


def heal_seam_gain(img: np.ndarray, valid_mask: np.ndarray | None = None, *, sig_lf: float = 48.0) -> np.ndarray:
    """Equalize low-frequency illumination drift using 3-pass box smoothing."""
    im = np.ascontiguousarray(img, dtype=np.float32)
    H, W = im.shape
    vm = np.ascontiguousarray(valid_mask, dtype=np.uint8) if valid_mask is not None else None
    out = np.empty((H, W), dtype=np.float32)
    rc = int(_get_lib().vct_heal_seam_gain_f32(
        im.ctypes.data, vm.ctypes.data if vm is not None else None,
        H, W, float(sig_lf), out.ctypes.data,
    ))
    if rc != 0:
        raise RuntimeError(f"vct_heal_seam_gain_f32 failed with status {rc}")
    return out
