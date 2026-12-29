"""3D cubical homology, surface metrics, and homotopy-guarded saddle bridge cutting."""
from __future__ import annotations

import ctypes
import math
from pathlib import Path
from typing import Any

import numpy as np

from ._loader import load_native_lib, native_lib_path

__all__ = [
    "betti_cubical_3d",
    "edt3d_to_mask",
    "voi_fg_3d",
    "surface_metrics_3d",
    "bridge_saddle_field_3d",
    "morse_bridge_cut_3d",
]

_LIB_PATH = native_lib_path(Path(__file__).resolve().parent, "libmorse_bridge")
_LIB: ctypes.CDLL | None = None


def _get_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    lib = load_native_lib(_LIB_PATH, uses_mkl=False)
    lib.vct_betti_cubical_u8.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.vct_betti_cubical_u8.restype = ctypes.c_int
    lib.vct_voi_fg_u8.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.vct_voi_fg_u8.restype = ctypes.c_int
    lib.vct_edt3d_to_mask_f32.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.vct_edt3d_to_mask_f32.restype = ctypes.c_int
    lib.vct_bridge_saddle_field_f32.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.vct_bridge_saddle_field_f32.restype = ctypes.c_int
    lib.vct_morse_bridge_cut_u8.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.vct_morse_bridge_cut_u8.restype = ctypes.c_int
    _LIB = lib
    return lib


def betti_cubical_3d(mask: np.ndarray) -> tuple[int, int, int, int]:
    """Compute exact `(beta0, beta1, beta2, chi)` for a 3D closed-cube complex (26-FG, 6-BG)."""
    m = np.ascontiguousarray(mask != 0, dtype=np.uint8)
    D, H, W = m.shape
    out = np.empty(4, dtype=np.int32)
    rc = int(_get_lib().vct_betti_cubical_u8(m.ctypes.data, D, H, W, out.ctypes.data))
    if rc != 0:
        raise RuntimeError(f"vct_betti_cubical_u8 failed with status {rc}")
    return int(out[0]), int(out[1]), int(out[2]), int(out[3])


def voi_fg_3d(gt: np.ndarray, pred: np.ndarray) -> tuple[float, float, float]:
    """Compute 26-connected foreground Variation of Information `(voi_split, voi_merge, voi_total)`."""
    g = np.ascontiguousarray(gt != 0, dtype=np.uint8)
    p = np.ascontiguousarray(pred != 0, dtype=np.uint8)
    D, H, W = g.shape
    out = np.empty(3, dtype=np.float64)
    rc = int(_get_lib().vct_voi_fg_u8(g.ctypes.data, p.ctypes.data, D, H, W, out.ctypes.data))
    if rc != 0:
        raise RuntimeError(f"vct_voi_fg_u8 failed with status {rc}")
    return float(out[0]), float(out[1]), float(out[2])


def edt3d_to_mask(mask: np.ndarray) -> np.ndarray:
    """Compute exact 3D Felzenszwalb-Huttenlocher Euclidean distance to nonzero voxels."""
    m = np.ascontiguousarray(mask != 0, dtype=np.uint8)
    D, H, W = m.shape
    out = np.empty((D, H, W), dtype=np.float32)
    rc = int(_get_lib().vct_edt3d_to_mask_f32(m.ctypes.data, D, H, W, out.ctypes.data))
    if rc != 0:
        raise RuntimeError(f"vct_edt3d_to_mask_f32 failed with status {rc}")
    return out


def _surface_voxels_6(mask_u8: np.ndarray) -> np.ndarray:
    m = mask_u8 != 0
    if not m.any():
        return m
    interior = np.zeros_like(m)
    interior[1:-1, 1:-1, 1:-1] = (
        m[1:-1, 1:-1, 1:-1]
        & m[:-2, 1:-1, 1:-1] & m[2:, 1:-1, 1:-1]
        & m[1:-1, :-2, 1:-1] & m[1:-1, 2:, 1:-1]
        & m[1:-1, 1:-1, :-2] & m[1:-1, 1:-1, 2:]
    )
    return m & (~interior)


def surface_metrics_3d(
    gt: np.ndarray,
    pred: np.ndarray,
    *,
    tau: float = 1.5,
    voi_scale: float = 0.5,
) -> dict[str, Any]:
    """Compute combined topology, surface-dice, and VOI score (`0.30*Topo + 0.35*SDice + 0.35*VOI`)."""
    g = np.ascontiguousarray(gt != 0, dtype=np.uint8)
    p = np.ascontiguousarray(pred != 0, dtype=np.uint8)
    bg = betti_cubical_3d(g)
    bp = betti_cubical_3d(p)

    topo_terms = []
    for k in range(3):
        if bg[k] == 0 and bp[k] == 0:
            topo_terms.append(1.0)
        elif bg[k] == 0 or bp[k] == 0:
            topo_terms.append(0.0)
        else:
            topo_terms.append(float(min(bg[k], bp[k]) / max(bg[k], bp[k])))
    topo_score = float(sum(topo_terms) / 3.0)

    sg = _surface_voxels_6(g)
    sp = _surface_voxels_6(p)
    nsg, nsp = int(sg.sum()), int(sp.sum())
    if nsg == 0 and nsp == 0:
        sdice = 1.0
    elif nsg == 0 or nsp == 0:
        sdice = 0.0
    else:
        dg = edt3d_to_mask(sg.astype(np.uint8))
        dp = edt3d_to_mask(sp.astype(np.uint8))
        hit_p = int((dg[sp] <= float(tau)).sum())
        hit_g = int((dp[sg] <= float(tau)).sum())
        sdice = float((hit_p + hit_g) / (nsg + nsp))

    voi_s, voi_m, voi_tot = voi_fg_3d(g, p)
    voi_score = float(math.exp(-float(voi_scale) * voi_tot))
    total = float(0.30 * topo_score + 0.35 * sdice + 0.35 * voi_score)
    return dict(
        total=total,
        topo_score=topo_score,
        surface_dice=sdice,
        voi_score=voi_score,
        voi_split=voi_s,
        voi_merge=voi_m,
        voi_total=voi_tot,
        betti_gt=bg,
        betti_pred=bp,
    )


def bridge_saddle_field_3d(
    vol: np.ndarray,
    *,
    sig_inner: float = 1.0,
    sig_sheet: float = 2.8,
    beta_align: float = 3.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute the index-1 sheet-normal saddle bridgeness field and local unit normals."""
    v = np.ascontiguousarray(vol, dtype=np.float32)
    D, H, W = v.shape
    br = np.empty((D, H, W), dtype=np.float32)
    nz = np.empty((D, H, W), dtype=np.float32)
    ny = np.empty((D, H, W), dtype=np.float32)
    nx = np.empty((D, H, W), dtype=np.float32)
    rc = int(_get_lib().vct_bridge_saddle_field_f32(
        v.ctypes.data, D, H, W,
        float(sig_inner), float(sig_sheet), float(beta_align),
        br.ctypes.data, nz.ctypes.data, ny.ctypes.data, nx.ctypes.data,
    ))
    if rc != 0:
        raise RuntimeError(f"vct_bridge_saddle_field_f32 failed with status {rc}")
    return br, nz, ny, nx


def morse_bridge_cut_3d(
    mask: np.ndarray,
    field: np.ndarray | None = None,
    *,
    sig_inner: float = 1.0,
    sig_sheet: float = 2.8,
    beta_align: float = 3.0,
    bridge_thr: float = 0.04,
    box_r: int = 5,
    max_cut_area: int = 36,
    min_cap_voxels: int = 6,
    cap_align_min: float = 0.45,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Sever microscopic inter-sheet bridges via homotopy-guarded local Dinic min-cuts."""
    m = np.ascontiguousarray(mask != 0, dtype=np.uint8)
    f = np.ascontiguousarray(mask, dtype=np.float32) if field is None else np.ascontiguousarray(field, dtype=np.float32)
    D, H, W = m.shape
    br, nz, ny, nx = bridge_saddle_field_3d(f, sig_inner=sig_inner, sig_sheet=sig_sheet, beta_align=beta_align)
    out = np.empty_like(m)
    stats = np.empty(3, dtype=np.int32)
    rc = int(_get_lib().vct_morse_bridge_cut_u8(
        m.ctypes.data, br.ctypes.data, f.ctypes.data,
        nz.ctypes.data, ny.ctypes.data, nx.ctypes.data,
        D, H, W,
        float(bridge_thr), int(box_r), int(max_cut_area), int(min_cap_voxels), float(cap_align_min),
        out.ctypes.data, stats.ctypes.data,
    ))
    if rc != 0:
        raise RuntimeError(f"vct_morse_bridge_cut_u8 failed with status {rc}")
    return out, dict(
        n_candidates=int(stats[0]),
        n_accepted=int(stats[1]),
        n_voxels_cut=int(stats[2]),
        bridgeness_max=float(br.max()),
    )
