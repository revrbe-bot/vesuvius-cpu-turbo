"""Zero-dependency adapters for `villa` / VC3D / `surface_m7_nnunet` workflows.

Provides three drop-in pure-CPU steps with structured `quality_report` outputs:
  1. ``postprocess_villa_surface`` — topology-guarded bridge cutting after surface prediction
  2. ``preprocess_villa_slab``     — optional seam healing + Helmholtz de-hazing before tracing/ink
  3. ``survey_villa_segment``      — metric survey, seam cliff, dropout, and sigma_z readiness check
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import tifffile

from .fresnel_lock import reslice_cubic
from .geoseam_heal import geoseam_heal_3d
from .helmholtz_dehaze import helmholtz_dehaze_3d
from .report import quality_report
from .stream_metric import stream_tifxyz_metric
from .zarr_io import cut_bridges_volume, open_volume, sample_tifxyz_slab, save_volume

__all__ = [
    "postprocess_villa_surface",
    "preprocess_villa_slab",
    "survey_villa_segment",
]


def postprocess_villa_surface(
    mask_path: str | Path,
    *,
    prob_path: str | Path | None = None,
    output_path: str | Path | None = None,
    level: str = "0",
    block_size: tuple[int, int, int] = (64, 128, 128),
    halo: int = 12,
    bridge_thr: float = 0.04,
    max_cut_area: int = 36,
    min_cap_voxels: int = 6,
    cap_align_min: float = 0.45,
    tau: float = 1.5,
    return_volume: bool = True,
) -> dict[str, Any]:
    """Drop-in post-processing step after `villa` / `surface_m7_nnunet` prediction.

    Cuts microscopic inter-sheet bridges via homotopy-guarded 3D Morse Dinic
    min-cut (halo-tiled when larger than `block_size`), optionally saves the
    cleaned volume, and returns a structured `quality_report`.
    """
    mask_in = (np.asarray(open_volume(mask_path, level=level)) != 0).astype(np.uint8)
    cleaned, stats = cut_bridges_volume(
        mask_path,
        field_path=prob_path,
        level=level,
        block_size=block_size,
        halo=halo,
        bridge_thr=bridge_thr,
        max_cut_area=max_cut_area,
        min_cap_voxels=min_cap_voxels,
        cap_align_min=cap_align_min,
    )
    saved_to = str(save_volume(cleaned, output_path)) if output_path is not None else None
    rep = quality_report(
        mask_before=mask_in,
        mask_after=cleaned,
        cut_stats=stats,
        field_used=prob_path is not None,
        tau=tau,
        title=f"villa postprocess report: {Path(mask_path).name}",
    )
    return {
        "output_path": saved_to,
        "mask": cleaned if return_volume else None,
        "stats": stats,
        "report": rep,
    }


def preprocess_villa_slab(
    volume_path: str | Path,
    *,
    tifxyz_dir: str | Path | None = None,
    output_path: str | Path | None = None,
    level: str = "0",
    mode: str = "deblur",
    coord: str = "slab",
    depth: int = 33,
    step_vox: float = 1.0,
    crop: tuple[int, int, int, int] | None = None,
    full_res: bool = False,
    heal_seams: bool = True,
    use_chiral: bool = True,
    log_compress: float = 0.0,
    blind_scale: bool = True,
    return_volume: bool = True,
) -> dict[str, Any]:
    """Pre-processing step before surface tracing or ink detection.

    When ``tifxyz_dir`` is given, streams only the minimal bounding sub-volume
    along the surface, optionally applies ``geoseam_heal_3d`` + cubic reslicing,
    and runs ``helmholtz_dehaze_3d`` with blind ``sigma_z`` auto-gating.
    """
    extra_warnings: list[str] = []
    geo_meta: dict[str, Any] | None = None
    bbox: tuple[int, int, int, int, int, int] | None = None
    dropout_before = None
    dropout_after = None

    if tifxyz_dir is not None:
        vol_src = open_volume(volume_path, level=level)
        slab, valid, bbox = sample_tifxyz_slab(
            vol_src, tifxyz_dir, depth=depth, step_vox=step_vox, crop=crop, full_res=full_res,
        )
        if heal_seams:
            geo = geoseam_heal_3d(slab, use_chiral=use_chiral, return_healed_mid=True)
            healed_slab = reslice_cubic(slab, geo["z_peak"], full_slab=True)
            if not valid.all():
                healed_slab = np.where(valid[None, :, :], healed_slab, 0.0).astype(np.float32)
            vol_in = healed_slab
            geo_meta = {"cliff_frac": float(geo["cliff_frac"])}
        else:
            vol_in = slab
    else:
        vol_in = np.asarray(open_volume(volume_path, level=level), dtype=np.float32)
        if coord == "slab":
            extra_warnings.append(
                "preprocess_villa_slab called with coord='slab' and tifxyz_dir=None; "
                "consider coord='isotropic' if sheets are not aligned with z."
            )

    vol_out, hh_meta = helmholtz_dehaze_3d(
        vol_in,
        mode=mode,
        coord=coord,
        log_compress=log_compress,
        blind_scale=blind_scale,
        return_meta=True,
    )
    saved_to = str(save_volume(vol_out, output_path)) if output_path is not None else None
    rep = quality_report(
        vol_before=vol_in,
        vol_after=vol_out,
        dehaze_meta=hh_meta,
        geo_meta=geo_meta,
        dropout_before_pct=dropout_before,
        dropout_after_pct=dropout_after,
        has_tifxyz=tifxyz_dir is not None,
        extra_warnings=extra_warnings,
        title=f"villa preprocess report: {Path(volume_path).name}",
    )
    return {
        "output_path": saved_to,
        "volume": vol_out if return_volume else None,
        "bbox": bbox,
        "dehaze_meta": hh_meta,
        "geo_meta": geo_meta,
        "report": rep,
    }


def survey_villa_segment(
    volume_path: str | Path,
    tifxyz_dir: str | Path,
    *,
    level: str = "0",
    depth: int = 33,
    step_vox: float = 1.0,
    crop: tuple[int, int, int, int] | None = None,
    full_res: bool = False,
    step_vox_um: float = 8.64,
    dropout_thr: float = 52.0,
    max_survey_side: int = 512,
) -> dict[str, Any]:
    """Survey a VC3D `.tifxyz` segment against its backing volume for pipeline readiness.

    Checks Riemannian stretch (`k50`, `area_cm2` when uncompressed strip-TIFF),
    step-seam discontinuities (`cliff_frac`), low-intensity dropout before/after
    geodesic healing, and blind ``sigma_z`` readiness for Helmholtz de-hazing.
    """
    txd = Path(tifxyz_dir)
    extra_warnings: list[str] = []
    metric_meta: dict[str, Any] | None = None
    if (txd / "meta.json").is_file() and (txd / "x.tif").is_file():
        try:
            metric_meta = stream_tifxyz_metric(txd, step_vox_um=step_vox_um)
        except Exception as exc:
            extra_warnings.append(f"stream_tifxyz_metric skipped ({exc}); using slab survey only.")
    else:
        extra_warnings.append("meta.json missing in .tifxyz directory; Riemannian metric survey skipped.")

    # Auto-bound huge surfaces to a centered crop when no explicit crop is supplied.
    effective_crop = crop
    sampled_center_crop = False
    if effective_crop is None:
        with tifffile.TiffFile(str(txd / "x.tif")) as tf:
            H, W = tf.pages[0].shape
        if H * W > (max_survey_side * max_survey_side):
            ch = min(H, int(max_survey_side))
            cw = min(W, int(max_survey_side))
            y0 = (H - ch) // 2
            x0 = (W - cw) // 2
            effective_crop = (y0, y0 + ch, x0, x0 + cw)
            sampled_center_crop = True
            extra_warnings.append(
                f"Surface ({H}x{W}) exceeded max_survey_side={max_survey_side}; surveyed center crop {effective_crop}."
            )

    vol_src = open_volume(volume_path, level=level)
    slab, valid, bbox = sample_tifxyz_slab(
        vol_src, txd, depth=depth, step_vox=step_vox, crop=effective_crop, full_res=full_res,
    )
    geo = geoseam_heal_3d(slab, use_chiral=True, return_healed_mid=True)
    raw_mid = slab[depth // 2]
    healed_mid = geo["healed_mid"]
    if valid.any() and float(np.percentile(raw_mid[valid], 95.0)) > dropout_thr:
        drop_before = float(100.0 * (raw_mid[valid] < dropout_thr).mean())
        drop_after = float(100.0 * (healed_mid[valid] < dropout_thr).mean())
    else:
        drop_before = None
        drop_after = None

    _, hh_meta = helmholtz_dehaze_3d(
        slab, mode="deblur", coord="slab", blind_scale=True, return_meta=True,
    )
    rep = quality_report(
        dehaze_meta=hh_meta,
        geo_meta={"cliff_frac": float(geo["cliff_frac"])},
        metric_meta=metric_meta,
        dropout_before_pct=drop_before,
        dropout_after_pct=drop_after,
        has_tifxyz=True,
        extra_warnings=extra_warnings,
        title=f"villa segment survey: {txd.name}",
    )
    # Remove bulky 2D array if present in metric_meta JSON payload
    slim_metric = None if metric_meta is None else {k: v for k, v in metric_meta.items() if k != "tile_area_cm2"}
    return {
        "bbox": bbox,
        "crop": effective_crop,
        "sampled_center_crop": sampled_center_crop,
        "metric": slim_metric,
        "cliff_frac": float(geo["cliff_frac"]),
        "dropout_before_pct": drop_before,
        "dropout_after_pct": drop_after,
        "sigma_z": float(hh_meta["sigma_z"]),
        "applied_scale": float(hh_meta["applied_scale"]),
        "dehaze_recommended": bool(hh_meta["applied_scale"] > 0.02),
        "heal_recommended": bool(geo["cliff_frac"] > 0.01),
        "report": rep,
    }
