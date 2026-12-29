"""Pure-CPU AVX2/oneMKL toolkit for Herculaneum scroll geometry, screening, and null testing."""
from __future__ import annotations

from .fresnel_lock import fresnel_surface_lock, heal_seam_gain, reslice_cubic
from .geoseam_heal import cliff_aware_heal, geoseam_heal_3d
from .greek_comb import exact_bessel_k1_threshold, greek_column_comb
from .helmholtz_dehaze import helmholtz_dehaze_3d, wiener_iso_3d
from .morse_bridge import (
    betti_cubical_3d,
    bridge_saddle_field_3d,
    edt3d_to_mask,
    morse_bridge_cut_3d,
    surface_metrics_3d,
    voi_fg_3d,
)
from .metric_pullback import (
    ewa_pullback_2d,
    ewa_pullback_batch,
    ewa_pullback_fullfov,
    rk2_field_pullback_ewa,
)
from .orthnull_edgesnap import ct_edgesnap, orthnull_chiral, phase_rand_3d
from .scatter_relief import box3_smooth, compute_scatter_relief
from .sieve import (
    conformal_lower_q,
    ct_sieve_u8,
    group_conformal_lower_q,
    sheet_gate_batch_u8,
)
from .stream_metric import (
    score_tile_coherence,
    scroll_sieve_u8,
    select_topk_windows,
    stream_tifxyz_metric,
)
from .report import (
    format_report_markdown,
    format_report_text,
    quality_report,
    report_to_json,
)
from .villa_adapter import (
    postprocess_villa_surface,
    preprocess_villa_slab,
    survey_villa_segment,
)
from .zarr_io import (
    cut_bridges_volume,
    heal_tifxyz_from_volume,
    open_volume,
    sample_tifxyz_slab,
    save_volume,
    screen_zarr_volume,
)

__version__ = "0.4.0"

__all__ = [
    "stream_tifxyz_metric",
    "score_tile_coherence",
    "scroll_sieve_u8",
    "select_topk_windows",
    "fresnel_surface_lock",
    "reslice_cubic",
    "heal_seam_gain",
    "geoseam_heal_3d",
    "cliff_aware_heal",
    "ewa_pullback_2d",
    "ewa_pullback_fullfov",
    "ewa_pullback_batch",
    "rk2_field_pullback_ewa",
    "ct_edgesnap",
    "phase_rand_3d",
    "orthnull_chiral",
    "greek_column_comb",
    "exact_bessel_k1_threshold",
    "helmholtz_dehaze_3d",
    "wiener_iso_3d",
    "betti_cubical_3d",
    "edt3d_to_mask",
    "voi_fg_3d",
    "surface_metrics_3d",
    "bridge_saddle_field_3d",
    "morse_bridge_cut_3d",
    "compute_scatter_relief",
    "box3_smooth",
    "ct_sieve_u8",
    "sheet_gate_batch_u8",
    "conformal_lower_q",
    "group_conformal_lower_q",
    "open_volume",
    "save_volume",
    "sample_tifxyz_slab",
    "heal_tifxyz_from_volume",
    "cut_bridges_volume",
    "screen_zarr_volume",
    "quality_report",
    "format_report_text",
    "format_report_markdown",
    "report_to_json",
    "postprocess_villa_surface",
    "preprocess_villa_slab",
    "survey_villa_segment",
]
