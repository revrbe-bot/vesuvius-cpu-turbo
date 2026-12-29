"""Streaming Riemannian metric, tile coherence, and window selection for .tifxyz meshes."""
from __future__ import annotations

import ctypes
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import tifffile
from scipy import ndimage as ndi

from ._loader import load_native_lib, native_lib_path

__all__ = [
    "stream_tifxyz_metric",
    "score_tile_coherence",
    "scroll_sieve_u8",
    "select_topk_windows",
]

_LIB_PATH = native_lib_path(Path(__file__).resolve().parent, "libtifxyz_metric")
_LIB: ctypes.CDLL | None = None

SIEVE_FEAT_NAMES = ("occ", "log_ax_lat", "log_d2_lat", "mid_rat", "tail_d2", "tail_d2m", "unif")


def _get_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    lib = load_native_lib(_LIB_PATH, uses_mkl=False)
    lib.vct_tifxyz_metric_chunk_f64.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_double,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64),
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_int),
    ]
    lib.vct_tifxyz_metric_chunk_f64.restype = ctypes.c_int

    lib.vct_tile_seam_coherence_f32.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.vct_tile_seam_coherence_f32.restype = ctypes.c_int

    lib.vct_scroll_sieve_u8.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.vct_scroll_sieve_u8.restype = ctypes.c_int

    lib.vct_topk_windows_f64.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.vct_topk_windows_f64.restype = ctypes.c_int
    _LIB = lib
    return lib


def stream_tifxyz_metric(
    tifxyz_dir: Path | str,
    *,
    chunk_rows: int = 128,
    tile_h: int = 128,
    tile_w: int = 256,
    step_vox_um: float = 8.64,
    k_stride: int = 16,
) -> dict[str, Any]:
    """Compute Riemannian surface area and stretch anisotropy over uncompressed strip-TIFF meshes.

    Streams rows directly via byte-offset seeks to avoid memory-mapping multi-GB TIFF files.
    """
    txd = Path(tifxyz_dir)
    meta = json.loads((txd / "meta.json").read_text(encoding="utf-8"))
    sc_x, sc_y = float(meta["scale"][0]), float(meta["scale"][1])
    lib = _get_lib()

    with (
        tifffile.TiffFile(str(txd / "x.tif")) as tfx,
        tifffile.TiffFile(str(txd / "y.tif")) as tfy,
        tifffile.TiffFile(str(txd / "z.tif")) as tfz,
    ):
        px, py, pz = tfx.pages[0], tfy.pages[0], tfz.pages[0]
        H, W = px.shape
        if px.compression != 1 or px.dtype != np.float32:
            raise ValueError(
                f"Expected uncompressed float32 strip TIFF, got compression={px.compression}, dtype={px.dtype}"
            )
        off_x, off_y, off_z = int(px.dataoffsets[0]), int(py.dataoffsets[0]), int(pz.dataoffsets[0])
        row_bytes = W * 4
        n_tx = (W - 1) // tile_w
        n_ty = (H - 1) // tile_h + 1
        tile_area = np.zeros((n_ty, n_tx), dtype=np.float64)
        px_to_cm2 = (float(step_vox_um) * 1e-4) ** 2
        tot_area = ctypes.c_double(0.0)
        tot_vq = ctypes.c_int64(0)
        k_chunks: list[np.ndarray] = []
        max_k = (chunk_rows * W) // max(k_stride, 1) + 64
        k_buf = np.empty(max_k, dtype=np.float32)

        with open(txd / "x.tif", "rb") as fx, open(txd / "y.tif", "rb") as fy, open(txd / "z.tif", "rb") as fz:
            prev = None
            for r0 in range(0, H, chunk_rows):
                r1 = min(H, r0 + chunk_rows)
                nr = r1 - r0
                cnt = nr * W
                fx.seek(off_x + r0 * row_bytes)
                fy.seek(off_y + r0 * row_bytes)
                fz.seek(off_z + r0 * row_bytes)
                xb = np.frombuffer(fx.read(cnt * 4), dtype=np.float32).reshape(nr, W)
                yb = np.frombuffer(fy.read(cnt * 4), dtype=np.float32).reshape(nr, W)
                zb = np.frombuffer(fz.read(cnt * 4), dtype=np.float32).reshape(nr, W)
                if prev is not None:
                    xb = np.ascontiguousarray(np.vstack([prev[0], xb]))
                    yb = np.ascontiguousarray(np.vstack([prev[1], yb]))
                    zb = np.ascontiguousarray(np.vstack([prev[2], zb]))
                    base_r = r0 - 1
                else:
                    base_r = r0
                ty = min(base_r // tile_h, n_ty - 1)
                row_acc = tile_area[ty]
                nk = ctypes.c_int(0)
                rc = int(lib.vct_tifxyz_metric_chunk_f64(
                    xb.ctypes.data, yb.ctypes.data, zb.ctypes.data,
                    xb.shape[0], W, float(sc_x), float(sc_y), float(px_to_cm2),
                    int(tile_w), int(n_tx), int(k_stride), int(max_k),
                    row_acc.ctypes.data, ctypes.byref(tot_area), ctypes.byref(tot_vq),
                    k_buf.ctypes.data, ctypes.byref(nk),
                ))
                if rc != 0:
                    raise RuntimeError(f"vct_tifxyz_metric_chunk_f64 failed with status {rc}")
                if nk.value > 0:
                    k_chunks.append(k_buf[: nk.value].copy())
                prev = (xb[-1:].copy(), yb[-1:].copy(), zb[-1:].copy())

        kv = np.concatenate(k_chunks) if k_chunks else np.array([1.0], dtype=np.float32)
        return dict(
            shape=(H, W),
            valid_quads=int(tot_vq.value),
            tot_area_cm2=float(tot_area.value),
            k50=float(np.percentile(kv, 50)),
            k95=float(np.percentile(kv, 95)),
            k99=float(np.percentile(kv, 99)),
            tile_area_cm2=tile_area,
            peak_buf_mb=(chunk_rows * W * 4 * 3) / 1e6,
        )


def score_tile_coherence(image: np.ndarray, *, thr_keep: float = 0.45) -> dict[str, Any]:
    """Score a 2D sheet tile for multi-scale line and glyph coherence while rejecting artifacts."""
    a = np.asarray(image, dtype=np.float32)
    if a.max() > 1.5:
        a = a / 255.0
    H, W = a.shape
    valid = np.isfinite(a)
    if (a == 0.0).mean() > 0.02:
        valid &= a > 1e-4
    if float(valid.mean()) < 0.25:
        return dict(score=0.0, keep=False, tag="EMPTY", best_scale=0, line_coh=0.0, glyph_coh=0.0)
    vals = a[valid]
    med = float(np.median(vals))
    dyn = float(np.percentile(vals, 95)) - float(np.percentile(vals, 5))
    if dyn < 0.05:
        return dict(score=0.0, keep=False, tag="BLANK", best_scale=0, line_coh=0.0, glyph_coh=0.0)
    af = np.ascontiguousarray(np.where(valid, (a - med) / (dyn + 1e-6), 0.0), dtype=np.float32)

    mdy = ctypes.c_float(0.0)
    mdx = ctypes.c_float(0.0)
    zy = ctypes.c_float(0.0)
    zx = ctypes.c_float(0.0)
    coh = ctypes.c_float(0.0)
    rc = int(_get_lib().vct_tile_seam_coherence_f32(
        af.ctypes.data, H, W,
        ctypes.byref(mdy), ctypes.byref(mdx), ctypes.byref(zy), ctypes.byref(zx), ctypes.byref(coh),
    ))
    if rc != 0:
        raise RuntimeError(f"vct_tile_seam_coherence_f32 failed with status {rc}")

    step_max = max(float(mdy.value), float(mdx.value))
    grid_orth = min(float(mdy.value), float(mdx.value))
    if step_max > 0.30 or grid_orth > 0.18 or max(float(zy.value), float(zx.value)) > 10.0:
        return dict(score=0.0, keep=False, tag="SEAM_GRID", best_scale=0, line_coh=0.0, glyph_coh=0.0)
    if float(coh.value) > 0.60:
        return dict(score=0.0, keep=False, tag="RING_FIBER", best_scale=0, line_coh=0.0, glyph_coh=0.0)

    best_sc = 0.0
    best_s = 1
    best_lc = 0.0
    best_gc = 0.0
    best_tag = "LOW_SIG"
    for s in (1, 2, 4):
        if min(H, W) // s < 64:
            continue
        cur = af if s == 1 else ndi.gaussian_filter(af, 0.7 * s)[::s, ::s]
        h, w = cur.shape
        cur_p95 = float(np.percentile(cur, 95))
        cur_hi = cur > max(0.35, 0.55 * cur_p95)
        blob_raw = float((ndi.distance_transform_edt(cur_hi)[cur_hi] > 5.0).mean()) if float(cur_hi.mean()) > 0.025 else 0.0
        hp = cur - ndi.gaussian_filter(cur, 7.0)
        hp_z = hp / (float(np.std(hp)) + 1e-6)
        bw = hp_z > 0.95
        if float(bw.mean()) < 0.015:
            continue
        lab, ncc = ndi.label(bw)
        areas = np.bincount(lab.ravel())[1:]
        tiny_frac = float(areas[areas < 6].sum() / max(areas.sum(), 1))
        mid_n = int(((areas >= 10) & (areas <= 500)).sum())
        mid_frac = float(mid_n / max(ncc, 1))
        blob_hp = float((ndi.distance_transform_edt(bw)[bw] > 4.0).mean()) if bw.any() else 1.0
        blob_tot = max(blob_hp, 0.9 * blob_raw)

        pos = np.maximum(hp_z, 0.0)
        lc_b = 0.0
        gc_b = 0.0
        for th in (-8.0, 0.0, 8.0):
            pr = pos if th == 0.0 else ndi.rotate(pos, th, reshape=False, order=1, mode="nearest")
            rp = pr.mean(axis=1)
            rp_c = rp - ndi.gaussian_filter1d(rp, 14.0)
            rden = float(np.mean(rp_c * rp_c)) + 1e-9
            ac_l = max((float(np.mean(rp_c[lg:] * rp_c[:-lg]) / rden) for lg in range(12, min(48, h // 3))), default=0.0)
            hi = rp > float(np.percentile(rp, 65.0))
            if hi.sum() >= 6:
                sr = pr[hi]
                sr_c = sr - sr.mean(axis=1, keepdims=True)
                cden = float(np.mean(sr_c * sr_c)) + 1e-9
                ac_g = max((float(np.mean(sr_c[:, lg:] * sr_c[:, :-lg]) / cden) for lg in range(8, min(28, w // 4))), default=0.0)
            else:
                ac_g = 0.0
            if math.sqrt(max(0.0, ac_l) * max(0.0, ac_g)) > math.sqrt(max(0.0, lc_b) * max(0.0, gc_b)):
                lc_b, gc_b = max(0.0, ac_l), max(0.0, ac_g)

        joint = math.sqrt(lc_b * gc_b)
        p_blob = math.exp(-8.0 * max(0.0, blob_tot - 0.14))
        p_dust = math.exp(-8.0 * max(0.0, tiny_frac - 0.20))
        p_ncc = min(1.0, max(0.0, (mid_n - 8) / 14.0))
        s_joint = min(1.0, max(0.0, (joint - 0.18) / 0.20))
        s_mid = min(1.0, mid_frac / 0.45)
        morph = 0.55 * s_joint + 0.25 * s_mid + 0.20 * p_ncc
        sc = float(np.clip(morph * p_blob * p_dust * (1.0 if joint >= 0.18 else 0.25), 0.0, 1.0))
        if blob_raw > 0.30 or mid_n < 10:
            sc *= 0.20
        if sc > best_sc:
            best_sc, best_s, best_lc, best_gc = sc, s, lc_b, gc_b
            best_tag = (
                "CANDIDATE" if sc >= thr_keep
                else ("BLOB" if blob_tot > 0.25 else ("DUST" if tiny_frac > 0.35 else "LOW_SIG"))
            )
    return dict(
        score=round(best_sc, 4),
        keep=bool(best_sc >= thr_keep),
        tag=best_tag,
        best_scale=best_s,
        line_coh=round(best_lc, 3),
        glyph_coh=round(best_gc, 3),
    )


def scroll_sieve_u8(slab_u8: np.ndarray, *, tile: int = 256, step: int = 256) -> dict[str, Any]:
    """Compute per-tile screening features and robust within-slab z-scores on a uint8 slab."""
    arr = np.ascontiguousarray(slab_u8, dtype=np.uint8)
    D, H, W = arr.shape
    ny = (H - tile) // step + 1 if H >= tile else 0
    nx = (W - tile) // step + 1 if W >= tile else 0
    if ny <= 0 or nx <= 0:
        return dict(grid_shape=(0, 0), features=np.zeros((0, 0, 7), np.float32), n_tiles=0)
    feats = np.empty((ny * nx, 7), dtype=np.float32)
    n_tot = int(_get_lib().vct_scroll_sieve_u8(
        arr.ctypes.data, D, H, W, int(tile), int(step), feats.ctypes.data
    ))
    valid = feats[:, 0] >= 0.25
    fz = np.zeros_like(feats)
    if valid.sum() >= 4:
        med = np.median(feats[valid], axis=0)
        iqr = (np.percentile(feats[valid], 75, axis=0) - np.percentile(feats[valid], 25, axis=0)) / 1.349 + 1e-5
        fz[valid] = np.clip((feats[valid] - med) / iqr, -4.0, 4.0)
    score = np.full(ny * nx, -9.0, dtype=np.float32)
    if valid.any():
        score[valid] = (
            0.25 * fz[valid, 0]
            + 0.25 * fz[valid, 2]
            + 0.20 * fz[valid, 3]
            + 0.15 * fz[valid, 4]
            + 0.15 * fz[valid, 6]
        )
    return dict(
        grid_shape=(ny, nx),
        feat_names=SIEVE_FEAT_NAMES,
        features=feats.reshape(ny, nx, 7),
        valid_mask=valid.reshape(ny, nx),
        scroll_z_score=score.reshape(ny, nx),
        n_tiles=n_tot,
        n_valid=int(valid.sum()),
    )


def select_topk_windows(
    scores: np.ndarray,
    area_cm2: np.ndarray,
    *,
    budget_cm2: float = 4.0,
    max_k: int = 5,
) -> list[dict[str, Any]]:
    """Select greedy non-overlapping top-k rectangular windows within an area budget."""
    sc = np.ascontiguousarray(np.maximum(scores, 0.0), dtype=np.float64)
    ar = np.ascontiguousarray(np.maximum(area_cm2, 0.0), dtype=np.float64)
    R, C = sc.shape
    r1 = np.empty(max_k, dtype=np.int32)
    r2 = np.empty(max_k, dtype=np.int32)
    c1 = np.empty(max_k, dtype=np.int32)
    c2 = np.empty(max_k, dtype=np.int32)
    osc = np.empty(max_k, dtype=np.float64)
    oar = np.empty(max_k, dtype=np.float64)
    found = int(_get_lib().vct_topk_windows_f64(
        sc.ctypes.data, ar.ctypes.data, R, C, float(budget_cm2), int(max_k),
        r1.ctypes.data, r2.ctypes.data, c1.ctypes.data, c2.ctypes.data,
        osc.ctypes.data, oar.ctypes.data,
    ))
    return [
        dict(
            rank=k + 1,
            box=(int(r1[k]), int(r2[k]), int(c1[k]), int(c2[k])),
            score=float(osc[k]),
            area_cm2=float(oar[k]),
        )
        for k in range(found)
    ]
