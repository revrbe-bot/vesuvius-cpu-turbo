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

from ._loader import load_native_lib, native_lib_path, warn_native_fallback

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


def _compute_stats_py(arr: np.ndarray) -> tuple[float, float, float, float]:
    mean_v = float(np.mean(arr, dtype=np.float64))
    std_v = float(np.sqrt(max(float(np.mean((arr.astype(np.float64) - mean_v) ** 2)), 1e-12)))
    flat = arr.ravel()
    step = max(1, flat.size // 24000)
    smp = np.sort(flat[::step])
    ns = smp.size
    med = float(smp[ns // 2])
    p01 = float(smp[int(0.01 * (ns - 1))])
    ad = np.sort(np.abs(smp - np.float32(med)))
    mad = float(ad[ns // 2]) * 1.4826
    return mean_v, std_v, mad, p01


def _estimate_sigma_z_py(arr: np.ndarray, mad: float) -> float:
    if mad < 1e-4 or arr.shape[0] < 3:
        return 1.0
    d2 = arr[:-2] - np.float32(2.0) * arr[1:-1] + arr[2:]
    flat = d2.ravel()
    step = max(1, flat.size // 24000)
    smp = np.sort(np.abs(flat[::step] * np.float32(1.0 / mad)))
    return float(smp[smp.size // 2]) * 1.4826 / float(np.sqrt(6.0))


def _helmholtz_deblur_py(
    arr: np.ndarray,
    *,
    az: float,
    axy: float,
    gamma_damp: float,
    log_compress: float,
    hetero_weights: bool,
    blind_scale: bool,
    match_std: bool,
    floor_clip: float | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy fallback matching ``vct_helmholtz_dehaze_f32`` for ``mode='deblur'``."""
    mean_v, std_v, mad_v, p01_v = _compute_stats_py(arr)
    if std_v < 1e-6 or mad_v < 1e-4:
        return arr.copy(), np.array([0.0, 0.0, mean_v, mean_v, 0.0], dtype=np.float32)

    sig_z = _estimate_sigma_z_py(arr, mad_v)
    scale = float(np.clip((0.265 - sig_z) / 0.129, 0.0, 1.0)) if blind_scale else 1.0
    if scale <= 0.02:
        return arr.copy(), np.array([sig_z, scale, mean_v, mean_v, 0.0], dtype=np.float32)

    az0 = az * scale
    axy0 = axy * scale

    def _lap_components(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        up = np.pad(u, ((1, 1), (1, 1), (1, 1)), mode="edge")
        uc = up[1:-1, 1:-1, 1:-1]
        lz = up[2:, 1:-1, 1:-1] + up[:-2, 1:-1, 1:-1] - 2.0 * uc
        lxy = (
            up[1:-1, 2:, 1:-1] + up[1:-1, :-2, 1:-1]
            + up[1:-1, 1:-1, 2:] + up[1:-1, 1:-1, :-2] - 4.0 * uc
        )
        return lz, lxy

    # Fast constant-coefficient linear/Huber path
    if not hetero_weights and log_compress <= 1e-4 and not match_std and floor_clip is None:
        if az0 > 0.0 or axy0 > 0.0:
            lz, lxy = _lap_components(arr)
            du = -(az0 * lz + axy0 * lxy)
            if gamma_damp > 0.0:
                sdu = float(np.sqrt(np.mean(du.astype(np.float64) ** 2))) + 1e-5
                dh = du / (1.0 + (gamma_damp / sdu) * np.abs(du))
                dm = float(np.mean(dh, dtype=np.float64))
                out = (arr + (dh - dm)).astype(np.float32, copy=False)
            else:
                out = (arr + du).astype(np.float32, copy=False)
        else:
            out = arr.copy()
        mean_out = float(np.mean(out, dtype=np.float64))
        return out, np.array([sig_z, scale, mean_v, mean_out, 0.0], dtype=np.float32)

    # General deblur path (optional log outlier compression / match_std / floor_clip / hetero)
    un = (arr - mean_v) / std_v
    if hetero_weights:
        from scipy import ndimage as ndi

        us = ndi.gaussian_filter(un, sigma=0.7, mode="nearest")
        gz = np.gradient(us, axis=0)
        gy = np.gradient(us, axis=1)
        gx = np.gradient(us, axis=2)
        gm = np.sqrt(gz * gz + gy * gy + gx * gx)
        gp90 = float(np.percentile(gm.ravel()[:: max(1, gm.size // 20000)], 90.0)) + 1e-5
        gs = np.minimum(gm / gp90, 1.5)
        wc = np.exp(-0.5 * ((us - 0.15) / 1.05) ** 2)
        wb = gs * np.exp(-0.5 * ((us + 0.55) / 0.55) ** 2)
        wi = 1.0 / (1.0 + np.exp(-2.5 * (us - 1.45)))
        wa = 1.0 / (1.0 + np.exp(2.5 * (us + 1.05)))
        mult = np.clip(0.58 + 0.62 * wc + 0.50 * wb - 0.28 * wi - 0.28 * wa, 0.25, 1.75)
        az_map = az0 * mult
        axy_map = axy0 * mult
    else:
        az_map = None
        axy_map = None

    def _div_a_grad(u: np.ndarray) -> np.ndarray:
        if az_map is None:
            lz, lxy = _lap_components(u)
            return az0 * lz + axy0 * lxy
        acc = np.zeros_like(u, dtype=np.float32)
        acc[:-1] += 0.5 * (az_map[:-1] + az_map[1:]) * (u[1:] - u[:-1])
        acc[1:] += 0.5 * (az_map[1:] + az_map[:-1]) * (u[:-1] - u[1:])
        acc[:, :-1] += 0.5 * (axy_map[:, :-1] + axy_map[:, 1:]) * (u[:, 1:] - u[:, :-1])
        acc[:, 1:] += 0.5 * (axy_map[:, 1:] + axy_map[:, :-1]) * (u[:, :-1] - u[:, 1:])
        acc[:, :, :-1] += 0.5 * (axy_map[:, :, :-1] + axy_map[:, :, 1:]) * (u[:, :, 1:] - u[:, :, :-1])
        acc[:, :, 1:] += 0.5 * (axy_map[:, :, 1:] + axy_map[:, :, :-1]) * (u[:, :, :-1] - u[:, :, 1:])
        return acc

    if log_compress > 1e-4:
        u_air = (p01_v - mean_v) / std_v
        sh = np.clip(un - u_air, 0.0, 6.0)
        tmp = np.exp(-log_compress * sh).astype(np.float32)
        du = -_div_a_grad(tmp)
        if gamma_damp > 0.0:
            sdi = float(np.sqrt(np.mean(du.astype(np.float64) ** 2))) + 1e-5
            du = du / (1.0 + (gamma_damp / sdi) * np.abs(du))
        ih = np.clip(tmp + du, float(np.exp(-log_compress * 6.5)), 1.02)
        mu = np.log(ih) * (-1.0 / log_compress)
    else:
        du = -_div_a_grad(un)
        if gamma_damp > 0.0:
            sdu = float(np.sqrt(np.mean(du.astype(np.float64) ** 2))) + 1e-5
            du = du / (1.0 + (gamma_damp / sdu) * np.abs(du))
        mu = un + du

    if floor_clip is not None:
        mu = np.maximum(mu, float(floor_clip))
    om = float(np.mean(mu, dtype=np.float64))
    if match_std:
        ov = max(float(np.mean((mu.astype(np.float64) - om) ** 2)), 1e-12)
        out = ((mu - om) * (std_v / np.sqrt(ov)) + mean_v).astype(np.float32)
    else:
        out = ((mu - om) * std_v + mean_v).astype(np.float32)
    mean_out = float(np.mean(out, dtype=np.float64))
    return out, np.array([sig_z, scale, mean_v, mean_out, 0.0], dtype=np.float32)


def _wiener_iso_3d_py(arr: np.ndarray, *, alpha: float, lam: float) -> np.ndarray:
    mean_v, std_v, _, _ = _compute_stats_py(arr)
    if std_v < 1e-6:
        return arr.copy()
    D, H, W = arr.shape
    un = (arr - mean_v) / std_v
    spec = np.fft.rfftn(un)
    kz = np.arange(D, dtype=np.float32)
    kz = np.where(kz <= D // 2, kz, kz - D)
    ky = np.arange(H, dtype=np.float32)
    ky = np.where(ky <= H // 2, ky, ky - H)
    kx = np.arange(W // 2 + 1, dtype=np.float32)
    lz = 2.0 * (1.0 - np.cos(2.0 * np.pi * kz / float(D)))[:, None, None]
    ly = 2.0 * (1.0 - np.cos(2.0 * np.pi * ky / float(H)))[None, :, None]
    lx = 2.0 * (1.0 - np.cos(2.0 * np.pi * kx / float(W)))[None, None, :]
    hf = 1.0 / (1.0 + float(alpha) * (lz + ly + lx))
    g = hf / (hf * hf + float(lam))
    out = np.fft.irfftn(spec * g, s=(D, H, W)).astype(np.float32)
    return (out * std_v + mean_v).astype(np.float32)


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

    Falls back to a pure-NumPy implementation with a ``RuntimeWarning`` when
    ``mode="deblur"`` (and ``tan_iters=0``) if the native C99/OpenMP library is
    unavailable. ``mode="topo_tangent"`` requires the compiled native kernel.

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

    used_fallback = False
    try:
        lib = _get_lib()
    except (FileNotFoundError, OSError) as exc:
        if mode != "deblur" or ti > 0 or tp > 0:
            raise RuntimeError(
                f"helmholtz_dehaze_3d(mode={mode!r}) requires the compiled native library "
                f"libhelmholtz_dehaze ({exc}). Run 'python build_native.py' or use mode='deblur'."
            ) from exc
        warn_native_fallback("helmholtz_dehaze_3d[deblur]", exc)
        out, meta_buf = _helmholtz_deblur_py(
            arr,
            az=az,
            axy=axy,
            gamma_damp=float(gamma_damp),
            log_compress=float(log_compress),
            hetero_weights=hetero_weights,
            blind_scale=blind_scale,
            match_std=match_std,
            floor_clip=floor_clip,
        )
        used_fallback = True
    else:
        rc = int(lib.vct_helmholtz_dehaze_f32(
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
        backend="numpy_fallback" if used_fallback else "native",
    )
    return out, meta


def wiener_iso_3d(
    vol: np.ndarray,
    *,
    alpha: float = 1.17,
    lam: float = 0.005,
) -> np.ndarray:
    """Portable 3D R2C FFT isotropic Wiener baseline (uses ``vct_fft.h`` or NumPy fallback)."""
    arr = np.ascontiguousarray(vol, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D array (D, H, W), got shape {arr.shape}.")
    D, H, W = arr.shape
    try:
        lib = _get_lib()
    except (FileNotFoundError, OSError) as exc:
        warn_native_fallback("wiener_iso_3d", exc)
        return _wiener_iso_3d_py(arr, alpha=float(alpha), lam=float(lam))
    out = np.empty_like(arr)
    rc = int(lib.vct_wiener_iso_3d_f32(
        arr.ctypes.data, D, H, W, float(alpha), float(lam), out.ctypes.data,
    ))
    if rc != 0:
        raise RuntimeError(f"vct_wiener_iso_3d_f32 failed with status {rc}")
    return out
