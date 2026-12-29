"""Fast uint8 CT tile screening, sheet-artifact gating, and conformal recall quantiles."""
from __future__ import annotations

import ctypes
import math
from pathlib import Path
from typing import Any

import numpy as np

from ._loader import load_native_lib, native_lib_path

__all__ = ["ct_sieve_u8", "sheet_gate_batch_u8", "conformal_lower_q", "group_conformal_lower_q"]

_LIB_PATH = native_lib_path(Path(__file__).resolve().parent, "libct_sieve")
_LIB: ctypes.CDLL | None = None

CT_FEAT_NAMES = (
    "occ", "log_cmu", "log_ax_lat", "log_d2_lat", "tail_d2",
    "z_rng", "wrap_q", "unif", "crack_aniso", "zero_hole_mid",
)
GATE_FEAT_NAMES = (
    "std_u8", "lf_blob_rat", "stroke_rat", "step_max",
    "col_spike", "row_spike", "fiber_aniso", "extreme_g_rat",
)


def _get_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    lib = load_native_lib(_LIB_PATH, uses_mkl=False)
    lib.vct_ct_sieve_u8.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.vct_ct_sieve_u8.restype = ctypes.c_int
    lib.vct_sheet_gate_batch_u8.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.vct_sheet_gate_batch_u8.restype = ctypes.c_int
    _LIB = lib
    return lib


def conformal_lower_q(cal_pos: np.ndarray, alpha: float = 0.05) -> float:
    """Compute the finite-sample conformal lower quantile at miscoverage level `alpha`."""
    s = np.sort(np.asarray(cal_pos, dtype=np.float64))
    n = s.size
    if n == 0:
        return -1e9
    k = max(0, min(n - 1, int(math.floor((n + 1) * alpha)) - 1))
    return float(s[k])


def group_conformal_lower_q(cal_pos: np.ndarray, cal_groups: np.ndarray, alpha: float = 0.05) -> float:
    """Compute the worst-group conformal lower quantile across groups with >= 15 samples."""
    qs = []
    for g in sorted(set(cal_groups)):
        sg = cal_pos[cal_groups == g]
        if sg.size >= 15:
            qs.append(conformal_lower_q(sg, alpha=alpha))
    return float(min(qs)) if qs else conformal_lower_q(cal_pos, alpha=alpha)


def ct_sieve_u8(slab_u8: np.ndarray, *, tile: int = 256, step: int = 256) -> dict[str, Any]:
    """Extract per-tile CT screening features and within-slab robust z-scores from a uint8 slab."""
    arr = np.ascontiguousarray(slab_u8, dtype=np.uint8)
    D, H, W = arr.shape
    ny = (H - tile) // step + 1 if H >= tile else 0
    nx = (W - tile) // step + 1 if W >= tile else 0
    if ny <= 0 or nx <= 0:
        return dict(
            grid_shape=(0, 0),
            features=np.zeros((0, 0, 10), np.float32),
            valid_mask=np.zeros((0, 0), bool),
            scroll_z_score=np.zeros((0, 0), np.float32),
            n_tiles=0,
        )
    feats = np.empty((ny * nx, 10), dtype=np.float32)
    n_tot = int(_get_lib().vct_ct_sieve_u8(arr.ctypes.data, D, H, W, int(tile), int(step), feats.ctypes.data))
    if n_tot < 0:
        raise RuntimeError(f"vct_ct_sieve_u8 failed with status {n_tot}")
    valid = feats[:, 0] >= 0.25
    score = np.full(ny * nx, -9.0, dtype=np.float32)
    if valid.sum() >= 4:
        fv = feats[valid]
        med = np.median(fv, axis=0)
        iqr = (np.percentile(fv, 75, axis=0) - np.percentile(fv, 25, axis=0)) / 1.349 + 1e-5
        fz = np.clip((fv - med) / iqr, -4.0, 4.0)
        score[valid] = (
            0.25 * fz[:, 1]
            + 0.15 * fz[:, 2]
            + 0.15 * fz[:, 5]
            + 0.15 * fz[:, 4]
            + 0.15 * fz[:, 0]
            + 0.15 * fz[:, 6]
        )
    return dict(
        grid_shape=(ny, nx),
        feat_names=CT_FEAT_NAMES,
        features=feats.reshape(ny, nx, 10),
        valid_mask=valid.reshape(ny, nx),
        scroll_z_score=score.reshape(ny, nx),
        n_tiles=n_tot,
    )


def sheet_gate_batch_u8(imgs_u8: np.ndarray) -> np.ndarray:
    """Compute 8 artifact-gate descriptors per image for a batch of `(B, H, W)` uint8 slices."""
    arr = np.ascontiguousarray(imgs_u8, dtype=np.uint8)
    B, H, W = arr.shape
    out = np.empty((B, 8), dtype=np.float32)
    rc = int(_get_lib().vct_sheet_gate_batch_u8(arr.ctypes.data, B, H, W, out.ctypes.data))
    if rc < 0:
        raise RuntimeError(f"vct_sheet_gate_batch_u8 failed with status {rc}")
    return out
