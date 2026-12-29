"""Huber-damped anisotropic Helmholtz de-hazing with planarity-gated tangent diffusion.

Physical coordinate convention:
  - ``coord="isotropic"`` (``alpha_z == alpha_xy``) should be used for isotropic 3D
    CT volumes where ``(z, y, x)`` share voxel spacing and sheets are not aligned
    with the z-axis.
  - ``coord="slab"`` (``alpha_z > alpha_xy``) applies specifically to normal-aligned
    slabs (for example, volumes sampled along a ``.tifxyz`` surface where ``z`` is
    the local sheet normal).

Optional ``log_compress > 0`` enables optional log-domain outlier compression
(``exp(-kappa * u) -> operator -> log``) to damp high-attenuation mineral spikes.
"""
from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Any

import numpy as np

from ._loader import load_native_lib, native_lib_path

__all__ = [
    "helmholtz_dehaze_3d",
    "wiener_iso_3d",
]

_LIB_PATH = native_lib_path(Path(__file__).resolve().parent, "libhelmholtz_dehaze")
_LIB: ctypes.CDLL | None = None


def _get_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    lib = load_native_lib(_LIB_PATH, uses_mkl=True)
    lib.vct_helmholtz_dehaze_f32.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int,
        ctypes.c_int, ctypes.c_float, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.vct_helmholtz_dehaze_f32.restype = ctypes.c_int
    lib.vct_wiener_iso_3d_f32.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_void_p,
    ]
    lib.vct_wiener_iso_3d_f32.restype = ctypes.c_int
    _LIB = lib
    return lib


def helmholtz_dehaze_3d(
    vol: np.ndarray,
    *,
    mode: str = "deblur",
    coord: str = "slab",
    alpha_z: float | None = None,
    alpha_xy: float | None = None,
    gamma_damp: float = 0.05,
    log_compress: float = 0.0,
    hetero_weights: bool = False,
    tan_iters: int | None = None,
    tan_post_iters: int | None = None,
    tan_step: float = 0.14,
    planarity_gate: bool = True,
    blind_scale: bool = True,
    match_std: bool = False,
    floor_clip: float | None = None,
    return_meta: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
    """Apply Huber-damped Helmholtz de-hazing to a 3D float32 volume.

    Parameters
    ----------
    vol : np.ndarray
        Input 3D volume of shape ``(D, H, W)``.
    mode : {"deblur", "topo_tangent"}
        - ``"deblur"`` (default): fast streaming Huber-damped Helmholtz sharpening
          (``tan_iters=0``; preserves exact DC mean and returns exact identity when
          ``blind_scale=True`` detects sharp/non-blurred input).
        - ``"topo_tangent"``: mild Huber-damped Helmholtz paired with 3D structure-tensor
          sheet-tangent diffusion (``tan_iters=10, tan_post_iters=5``) gated by
          squared Westin planarity ``c_p^2 = ((lambda_3 - lambda_2) / lambda_3)^2``.
    coord : {"slab", "isotropic"}
        Coordinate convention controlling default ``(alpha_z, alpha_xy)``:
        - ``"slab"`` (default): normal-aligned slab where ``z`` is the sheet normal
          (``alpha_z > alpha_xy`` is physically motivated).
        - ``"isotropic"``: general isotropic 3D volume (sets ``alpha_z == alpha_xy``).
    log_compress : float
        Strength ``>= 0`` of optional log-domain outlier compression used to damp
        high-attenuation mineral spikes (``0.0`` disables it and keeps linear mode).
    blind_scale : bool
        If True, gates operator strength by the axial second-derivative smoothness
        estimator ``sigma_z`` (returns exact identity for sharp scans, pure noise,
        or constant zero-air blocks).
    """
    if mode not in ("deblur", "topo_tangent"):
        raise ValueError(f"Unsupported mode={mode!r}; expected 'deblur' or 'topo_tangent'.")
    if coord not in ("slab", "isotropic"):
        raise ValueError(f"Unsupported coord={coord!r}; expected 'slab' or 'isotropic'.")

    if mode == "deblur":
        def_az, def_axy = (1.10, 0.45) if coord == "slab" else (0.55, 0.55)
        def_ti, def_tp = 0, 0
    else:
        def_az, def_axy = (0.55, 0.35) if coord == "slab" else (0.35, 0.35)
        def_ti, def_tp = 10, 5

    az = float(def_az if alpha_z is None else alpha_z)
    axy = float(def_axy if alpha_xy is None else alpha_xy)
    ti = int(def_ti if tan_iters is None else tan_iters)
    tp = int(def_tp if tan_post_iters is None else tan_post_iters)

    arr = np.ascontiguousarray(vol, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D array (D, H, W), got shape {arr.shape}.")
    D, H, W = arr.shape
    out = np.empty_like(arr)
    meta_buf = np.empty(5, dtype=np.float32)
    use_fl = 1 if floor_clip is not None else 0
    fl = float(floor_clip) if floor_clip is not None else 0.0

    rc = int(_get_lib().vct_helmholtz_dehaze_f32(
        arr.ctypes.data, D, H, W,
        az, axy, float(gamma_damp), float(log_compress),
        1 if blind_scale else 0, 1 if hetero_weights else 0,
        ti, tp, float(tan_step), 1 if planarity_gate else 0,
        1 if match_std else 0, fl, use_fl,
        out.ctypes.data, meta_buf.ctypes.data,
    ))
    if rc != 0:
        raise RuntimeError(f"vct_helmholtz_dehaze_f32 failed with status {rc}")

    if not return_meta:
        return out
    mean_in = float(meta_buf[2])
    mean_out = float(meta_buf[3])
    meta = dict(
        mode=mode,
        coord=coord,
        alpha_z=az,
        alpha_xy=axy,
        sigma_z=float(meta_buf[0]),
        applied_scale=float(meta_buf[1]),
        mean_in=mean_in,
        mean_out=mean_out,
        dc_ratio=float(mean_out / mean_in) if abs(mean_in) > 1e-6 else 1.0,
        mean_planarity=float(meta_buf[4]),
    )
    return out, meta


def wiener_iso_3d(
    vol: np.ndarray,
    *,
    alpha: float = 1.17,
    lam: float = 0.005,
) -> np.ndarray:
    """Portable 3D R2C FFT isotropic Wiener baseline (uses ``vct_fft.h``)."""
    arr = np.ascontiguousarray(vol, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D array (D, H, W), got shape {arr.shape}.")
    D, H, W = arr.shape
    out = np.empty_like(arr)
    rc = int(_get_lib().vct_wiener_iso_3d_f32(
        arr.ctypes.data, D, H, W, float(alpha), float(lam), out.ctypes.data,
    ))
    if rc != 0:
        raise RuntimeError(f"vct_wiener_iso_3d_f32 failed with status {rc}")
    return out
