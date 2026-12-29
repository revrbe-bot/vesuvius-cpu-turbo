"""3D geodesic seam healing and cliff-aware illumination equalization."""
from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Any

import numpy as np

from ._loader import load_native_lib, native_lib_path
from .fresnel_lock import reslice_cubic

__all__ = ["geoseam_heal_3d", "cliff_aware_heal"]

_LIB_PATH = native_lib_path(Path(__file__).resolve().parent, "libgeoseam_heal")
_LIB: ctypes.CDLL | None = None


def _get_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    lib = load_native_lib(_LIB_PATH, uses_mkl=False)
    lib.vct_geoseam_heal_3d_f32.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_float, ctypes.c_int, ctypes.c_float, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.vct_geoseam_heal_3d_f32.restype = ctypes.c_int
    lib.vct_cliff_aware_heal_f32.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_void_p,
    ]
    lib.vct_cliff_aware_heal_f32.restype = ctypes.c_int
    _LIB = lib
    return lib


def geoseam_heal_3d(
    vol: np.ndarray,
    *,
    ds: int = 4,
    z_margin: int = 3,
    lam: float = 0.65,
    cap: float = 6.5,
    anchor_w: float = 0.015,
    cliff_thr: float = 1.6,
    crest_rad: int = 0,
    tether: float = 0.04,
    use_chiral: bool = True,
    return_healed_mid: bool = False,
    sig_lf: float = 48.0,
) -> dict[str, Any]:
    """Track a continuous recto surface across mesh seams, holes, and steep folds."""
    arr = np.ascontiguousarray(vol, dtype=np.float32)
    D, H, W = arr.shape
    z_star = np.empty((H, W), dtype=np.float32)
    z_peak = np.empty((H, W), dtype=np.float32)
    cliff = np.empty((H, W), dtype=np.float32)
    hole = np.empty((H, W), dtype=np.uint8)
    pdrop = np.empty((H, W), dtype=np.uint8)
    meta = np.empty(4, dtype=np.float64)
    rc = int(_get_lib().vct_geoseam_heal_3d_f32(
        arr.ctypes.data, D, H, W,
        int(ds), int(z_margin), float(lam), float(cap), float(anchor_w),
        float(cliff_thr), int(crest_rad), float(tether), 1 if use_chiral else 0,
        z_star.ctypes.data, z_peak.ctypes.data, cliff.ctypes.data,
        hole.ctypes.data, pdrop.ctypes.data, meta.ctypes.data,
    ))
    if rc != 0:
        raise RuntimeError(f"vct_geoseam_heal_3d_f32 failed with status {rc}")
    out: dict[str, Any] = dict(
        z_star=z_star,
        z_peak=z_peak,
        cliff=cliff,
        hole_mask=hole.astype(bool),
        pdrop_mask=pdrop.astype(bool),
        valid_mask=(hole == 0) & (pdrop == 0),
        off_dom=float(meta[0]),
        off_rise=float(meta[1]),
        off_fall=float(meta[2]),
        cliff_frac=float(meta[3]),
    )
    if return_healed_mid:
        foc_mid = reslice_cubic(arr, z_peak, full_slab=False)
        out["focused_mid"] = foc_mid
        out["healed_mid"] = cliff_aware_heal(foc_mid, out["valid_mask"], cliff, sig_lf=sig_lf)
    return out


def cliff_aware_heal(
    img: np.ndarray,
    valid_mask: np.ndarray | None = None,
    cliff: np.ndarray | None = None,
    *,
    sig_lf: float = 48.0,
) -> np.ndarray:
    """Apply cliff-aware low-frequency illumination equalization without blurring fine edges."""
    im = np.ascontiguousarray(img, dtype=np.float32)
    H, W = im.shape
    vm = np.ascontiguousarray(valid_mask, dtype=np.uint8) if valid_mask is not None else None
    cf = np.ascontiguousarray(cliff, dtype=np.float32) if cliff is not None else None
    out = np.empty((H, W), dtype=np.float32)
    rc = int(_get_lib().vct_cliff_aware_heal_f32(
        im.ctypes.data,
        vm.ctypes.data if vm is not None else None,
        cf.ctypes.data if cf is not None else None,
        H, W, float(sig_lf), out.ctypes.data,
    ))
    if rc != 0:
        raise RuntimeError(f"vct_cliff_aware_heal_f32 failed with status {rc}")
    return out
