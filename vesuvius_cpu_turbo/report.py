"""Structured quality report generation and failure-mode diagnosis.

Produces clean JSON, terminal text, and Markdown summaries covering:
  - 3D topology & bridge-cutting metrics: Betti before->after (db0, db1, db2),
    cut voxels & % FG, unique cut components, SDice, and VOI.
  - Helmholtz de-hazing & gate checks: blind sigma_z & applied_scale, DC ratio,
    axial contrast (gz_std), and mineral/tail overshoot warning.
  - Surface seam/metric readiness: k50, area_cm2, cliff_frac, and dropout.
"""
from __future__ import annotations

import json
from typing import Any

import numpy as np

from .morse_bridge import betti_cubical_3d, surface_metrics_3d

__all__ = [
    "quality_report",
    "format_report_text",
    "format_report_markdown",
    "report_to_json",
]

_MAX_BETTI_VOXELS = 256 ** 3


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return str(obj)


def _add_diag(
    diagnoses: list[dict[str, str]],
    code: str,
    severity: str,
    message: str,
    recommendation: str,
) -> None:
    diagnoses.append({
        "code": code,
        "severity": severity,
        "message": message,
        "recommendation": recommendation,
    })


def _compute_tail_overshoot(
    vol_before: np.ndarray,
    vol_after: np.ndarray,
    *,
    mineral_mask: np.ndarray | None = None,
    baseline_val: float | None = None,
) -> dict[str, Any]:
    fb = np.asarray(vol_before, dtype=np.float32)
    fa = np.asarray(vol_after, dtype=np.float32)
    if mineral_mask is not None:
        mm = np.asarray(mineral_mask, dtype=bool)
        kind = "mineral_mask"
    else:
        sample = fb.ravel()[:: max(1, fb.size // 200000)]
        thr = float(np.percentile(sample, 99.9))
        mm = fb >= thr
        kind = "p99.9_tail_proxy"
    if not mm.any():
        return {"kind": kind, "overshoot_pct": 0.0, "peak_before": float(fb.max()), "peak_after": float(fa.max())}
    peak_b = float(fb[mm].max())
    peak_a = float(fa[mm].max())
    ref_peak = peak_b if baseline_val is None else float(baseline_val)
    p10 = float(np.percentile(fb.ravel()[:: max(1, fb.size // 200000)], 10.0))
    span = max(ref_peak - p10, 1e-6)
    overshoot_pct = float(100.0 * max(0.0, peak_a - ref_peak) / span)
    return {
        "kind": kind,
        "overshoot_pct": round(overshoot_pct, 3),
        "peak_before": round(peak_b, 4),
        "peak_after": round(peak_a, 4),
        "ref_peak": round(ref_peak, 4),
    }


def quality_report(
    *,
    mask_before: np.ndarray | None = None,
    mask_after: np.ndarray | None = None,
    gt_mask: np.ndarray | None = None,
    cut_stats: dict[str, Any] | None = None,
    field_used: bool | None = None,
    tau: float = 1.5,
    vol_before: np.ndarray | None = None,
    vol_after: np.ndarray | None = None,
    dehaze_meta: dict[str, Any] | None = None,
    wiener_ref: np.ndarray | None = None,
    mineral_mask: np.ndarray | None = None,
    mineral_baseline: float | None = None,
    geo_meta: dict[str, Any] | None = None,
    metric_meta: dict[str, Any] | None = None,
    dropout_before_pct: float | None = None,
    dropout_after_pct: float | None = None,
    has_tifxyz: bool | None = None,
    title: str = "vesuvius-cpu-turbo quality report",
    extra_warnings: list[str] | None = None,
) -> dict[str, Any]:
    """Build a structured quality & failure-mode diagnosis report.

    Accepts any subset of mask cleanup, Helmholtz de-hazing, and surface-audit
    inputs and returns a JSON-serializable dictionary.
    """
    rep: dict[str, Any] = {
        "title": title,
        "topology": None,
        "dehaze": None,
        "surface": None,
        "diagnoses": [],
    }
    diagnoses: list[dict[str, str]] = rep["diagnoses"]

    # 1. Topology & bridge cutting summary
    if mask_before is not None or mask_after is not None or cut_stats is not None:
        topo: dict[str, Any] = {}
        cs = dict(cut_stats) if cut_stats else {}

        mb = None if mask_before is None else (np.asarray(mask_before) != 0).astype(np.uint8)
        ma = None if mask_after is None else (np.asarray(mask_after) != 0).astype(np.uint8)
        gt = None if gt_mask is None else (np.asarray(gt_mask) != 0).astype(np.uint8)

        b_bef = cs.get("betti_before")
        b_aft = cs.get("betti_after")
        if mb is not None and b_bef is None and mb.size <= _MAX_BETTI_VOXELS:
            b_bef = betti_cubical_3d(mb)
        if ma is not None and b_aft is None and ma.size <= _MAX_BETTI_VOXELS:
            b_aft = betti_cubical_3d(ma)

        if b_bef is not None:
            b_bef = tuple(int(v) for v in b_bef[:3])
            topo["betti_before"] = {"b0": b_bef[0], "b1": b_bef[1], "b2": b_bef[2]}
        if b_aft is not None:
            b_aft = tuple(int(v) for v in b_aft[:3])
            topo["betti_after"] = {"b0": b_aft[0], "b1": b_aft[1], "b2": b_aft[2]}
        if b_bef is not None and b_aft is not None:
            topo["betti_delta"] = {
                "db0": b_aft[0] - b_bef[0],
                "db1": b_aft[1] - b_bef[1],
                "db2": b_aft[2] - b_bef[2],
            }

        fg_before = int(mb.sum()) if mb is not None else cs.get("fg_voxels_before")
        if fg_before is not None:
            topo["fg_voxels_before"] = int(fg_before)
            if mb is not None:
                topo["fg_pct_before"] = round(100.0 * float(fg_before) / max(mb.size, 1), 4)

        if mb is not None and ma is not None:
            n_vcut = int(((mb > 0) & (ma == 0)).sum())
        elif "n_voxels_cut" in cs:
            n_vcut = int(cs["n_voxels_cut"])
        else:
            n_vcut = None
        if n_vcut is not None:
            topo["voxels_cut"] = n_vcut
            if fg_before and fg_before > 0:
                topo["pct_fg_cut"] = round(100.0 * float(n_vcut) / float(fg_before), 5)

        n_uniq = cs.get("n_unique_cut_components", cs.get("n_accepted"))
        if n_uniq is not None:
            topo["n_unique_cut_components"] = int(n_uniq)
        if "n_block_cuts_with_halo" in cs:
            topo["n_block_cuts_with_halo"] = int(cs["n_block_cuts_with_halo"])
        if "n_blocks" in cs:
            topo["n_blocks"] = int(cs["n_blocks"])
        if "bridgeness_max" in cs:
            topo["bridgeness_max"] = round(float(cs["bridgeness_max"]), 6)

        ref_for_metrics = gt if gt is not None else mb
        if ref_for_metrics is not None and ma is not None and ref_for_metrics.size <= _MAX_BETTI_VOXELS:
            sm = surface_metrics_3d(ref_for_metrics, ma, tau=tau)
            topo["metrics_vs"] = "gt_mask" if gt is not None else "mask_before"
            topo["sdice"] = round(float(sm["surface_dice"]), 6)
            topo["voi_split"] = round(float(sm["voi_split"]), 6)
            topo["voi_merge"] = round(float(sm["voi_merge"]), 6)
            topo["voi_total"] = round(float(sm["voi_total"]), 6)
            topo["voi_score"] = round(float(sm["voi_score"]), 6)
            topo["topo_score"] = round(float(sm["topo_score"]), 6)
            topo["total_score"] = round(float(sm["total"]), 6)

        if field_used is not None:
            topo["field_used"] = bool(field_used)

        rep["topology"] = topo

        # Topology diagnoses
        if field_used is False:
            _add_diag(
                diagnoses,
                "no_prob_guidance",
                "warning",
                "morse_bridge_cut_3d ran without a probability/CT guidance field (field=None).",
                "Pass --field / prob_path from surface_m7_nnunet when available to minimize sheet-wall cuts.",
            )
        if topo.get("pct_fg_cut", 0.0) > 1.0:
            _add_diag(
                diagnoses,
                "high_cut_fraction",
                "warning",
                f"Cut voxels reached {topo['pct_fg_cut']:.3f}% of foreground (> 1.0%).",
                "Check for non-neural mask fragmentation, verify sheet normals, or raise bridge_thr / cap_align_min.",
            )
        delta = topo.get("betti_delta")
        if delta and delta["db0"] > 0 and delta["db1"] >= 0:
            _add_diag(
                diagnoses,
                "b0_rise_without_b1_drop",
                "warning",
                f"Components rose (db0={delta['db0']:+d}) without reducing handles (db1={delta['db1']:+d}).",
                "Inspect local cuts for thin-sheet severing or misaligned caps; try passing a soft probability field.",
            )
        if topo.get("n_unique_cut_components") == 0 and topo.get("bridgeness_max") is not None:
            _add_diag(
                diagnoses,
                "zero_cuts_check_thickness",
                "info",
                "Zero bridge cuts accepted (clean stack, or bridges exceed max_cut_area / box_r).",
                "If visible bridges remain, increase box_r/max_cut_area cautiously or inspect bridgeness_max vs bridge_thr.",
            )

    # 2. Helmholtz de-hazing summary
    if vol_before is not None or vol_after is not None or dehaze_meta is not None:
        dh: dict[str, Any] = {}
        dm = dict(dehaze_meta) if dehaze_meta else {}
        for k in ("mode", "coord", "alpha_z", "alpha_xy", "sigma_z", "applied_scale", "mean_in", "mean_out", "dc_ratio", "mean_planarity", "backend"):
            if k in dm:
                v = dm[k]
                dh[k] = round(float(v), 6) if isinstance(v, (int, float, np.floating, np.integer)) and k not in ("alpha_z", "alpha_xy") else v

        if vol_before is not None and vol_after is not None:
            fb = np.asarray(vol_before, dtype=np.float32)
            fa = np.asarray(vol_after, dtype=np.float32)
            if "mean_in" not in dh:
                dh["mean_in"] = round(float(np.mean(fb, dtype=np.float64)), 6)
            if "mean_out" not in dh:
                dh["mean_out"] = round(float(np.mean(fa, dtype=np.float64)), 6)
            if "dc_ratio" not in dh:
                dh["dc_ratio"] = round(float(dh["mean_out"] / dh["mean_in"]) if abs(dh["mean_in"]) > 1e-6 else 1.0, 6)
            if fb.shape[0] >= 2:
                dh["gz_std_before"] = round(float(np.std(np.diff(fb, axis=0))), 4)
                dh["gz_std_after"] = round(float(np.std(np.diff(fa, axis=0))), 4)
            ov = _compute_tail_overshoot(fb, fa, mineral_mask=mineral_mask, baseline_val=mineral_baseline)
            dh["mineral_overshoot"] = ov
            if wiener_ref is not None:
                ov_w = _compute_tail_overshoot(fb, np.asarray(wiener_ref, dtype=np.float32), mineral_mask=mineral_mask, baseline_val=mineral_baseline)
                dh["wiener_overshoot_pct"] = ov_w["overshoot_pct"]

        rep["dehaze"] = dh

        sc = dh.get("applied_scale")
        if sc is not None and float(sc) <= 0.02:
            _add_diag(
                diagnoses,
                "blind_gate_identity",
                "info",
                f"Blind sigma_z gate returned exact identity (sigma_z={dh.get('sigma_z')}, applied_scale={sc}).",
                "Expected for sharp scans (pag0/pag50), non-Paganin L3, air, or white noise. Do NOT force blind_scale=False on L3.",
            )
        dc = dh.get("dc_ratio")
        if dc is not None and abs(float(dc) - 1.0) > 1e-4:
            _add_diag(
                diagnoses,
                "dc_drift",
                "warning",
                f"Global DC ratio drifted from 1.000000 to {float(dc):.6f}.",
                "Check for NaN/Inf inputs, extreme clipping, or custom post-scaling.",
            )
        ov_info = dh.get("mineral_overshoot")
        if ov_info and float(ov_info.get("overshoot_pct", 0.0)) > 15.0:
            _add_diag(
                diagnoses,
                "mineral_overshoot_warning",
                "warning",
                f"High-intensity {ov_info['kind']} overshoot is {ov_info['overshoot_pct']:.2f}% (> 15%).",
                "Increase gamma_damp (Huber damping) or enable optional log_compress > 0 (e.g. 0.55) to damp mineral spikes.",
            )
        if dh.get("coord") == "slab" and has_tifxyz is False:
            _add_diag(
                diagnoses,
                "slab_coord_advisory",
                "info",
                "coord='slab' (alpha_z > alpha_xy) used without a .tifxyz normal-aligned surface.",
                "For general isotropic 3D CT sub-volumes, use coord='isotropic' (alpha_z == alpha_xy).",
            )

    # 3. Surface seam & Riemannian metric audit summary
    if geo_meta is not None or metric_meta is not None or dropout_before_pct is not None:
        surf: dict[str, Any] = {}
        if metric_meta:
            for k in ("k50", "k95", "k99", "tot_area_cm2", "valid_quads", "peak_buf_mb", "shape"):
                if k in metric_meta:
                    v = metric_meta[k]
                    surf[k] = round(float(v), 4) if isinstance(v, (int, float, np.floating, np.integer)) and k not in ("valid_quads",) else v
        if geo_meta and "cliff_frac" in geo_meta:
            surf["cliff_frac"] = round(float(geo_meta["cliff_frac"]), 6)
        if dropout_before_pct is not None:
            surf["dropout_before_pct"] = round(float(dropout_before_pct), 4)
        if dropout_after_pct is not None:
            surf["dropout_after_pct"] = round(float(dropout_after_pct), 4)
        rep["surface"] = surf

        cf = surf.get("cliff_frac")
        if cf is not None and float(cf) > 0.01:
            _add_diag(
                diagnoses,
                "high_seam_cliff",
                "warning",
                f"Detected step-discontinuity cliff_frac={float(cf):.4f} (> 1.0%).",
                "Run geoseam_heal_3d (or vesuvius-turbo heal-surface) before surface tracing or ink detection.",
            )

    if extra_warnings:
        for msg in extra_warnings:
            _add_diag(diagnoses, "advisory", "warning", msg, "Review input parameters and volume metadata.")

    if not diagnoses:
        _add_diag(diagnoses, "healthy", "ok", "All checked metrics are within nominal thresholds.", "No action required.")
    return rep


def format_report_text(rep: dict[str, Any]) -> str:
    """Format a `quality_report` dict as concise terminal text."""
    lines = [f"=== {rep.get('title', 'quality report')} ==="]
    topo = rep.get("topology")
    if topo:
        lines.append("[Topology / Bridge Cutting]")
        if "betti_before" in topo and "betti_after" in topo:
            bb, ba, bd = topo["betti_before"], topo["betti_after"], topo.get("betti_delta", {})
            lines.append(
                f"  Betti (b0,b1,b2): ({bb['b0']}, {bb['b1']}, {bb['b2']}) -> "
                f"({ba['b0']}, {ba['b1']}, {ba['b2']})  "
                f"[db0={bd.get('db0', 0):+d}, db1={bd.get('db1', 0):+d}, db2={bd.get('db2', 0):+d}]"
            )
        if "voxels_cut" in topo:
            pct = f" ({topo['pct_fg_cut']:.4f}% FG)" if "pct_fg_cut" in topo else ""
            uniq = topo.get("n_unique_cut_components", "n/a")
            halo_s = f" (block sum w/ halo: {topo['n_block_cuts_with_halo']})" if "n_block_cuts_with_halo" in topo else ""
            lines.append(f"  Cut voxels: {topo['voxels_cut']}{pct} | unique cuts: {uniq}{halo_s}")
        if "sdice" in topo:
            lines.append(
                f"  vs {topo['metrics_vs']}: Total={topo['total_score']:.4f} | "
                f"Topo={topo['topo_score']:.4f} | SDice={topo['sdice']:.4f} | "
                f"VOI={topo['voi_total']:.4f} (score={topo['voi_score']:.4f})"
            )

    dh = rep.get("dehaze")
    if dh:
        lines.append("[Helmholtz De-Hazing]")
        lines.append(
            f"  mode={dh.get('mode')} coord={dh.get('coord')} backend={dh.get('backend', 'native')} | "
            f"sigma_z={dh.get('sigma_z')} applied_scale={dh.get('applied_scale')} | DC={dh.get('dc_ratio')}"
        )
        if "gz_std_before" in dh:
            lines.append(f"  axial gz_std: {dh['gz_std_before']} -> {dh['gz_std_after']}")
        if "mineral_overshoot" in dh:
            ov = dh["mineral_overshoot"]
            w_str = f" (Wiener: {dh['wiener_overshoot_pct']:.2f}%)" if "wiener_overshoot_pct" in dh else ""
            lines.append(f"  {ov['kind']} overshoot: {ov['overshoot_pct']:.2f}%{w_str}")

    surf = rep.get("surface")
    if surf:
        lines.append("[Surface Audit]")
        parts = []
        for k in ("k50", "tot_area_cm2", "cliff_frac", "dropout_before_pct", "dropout_after_pct"):
            if k in surf:
                parts.append(f"{k}={surf[k]}")
        if parts:
            lines.append("  " + " | ".join(parts))

    lines.append("[Diagnosis]")
    for d in rep.get("diagnoses", []):
        lines.append(f"  [{d['severity'].upper()}] {d['code']}: {d['message']} -> {d['recommendation']}")
    return "\n".join(lines)


def format_report_markdown(rep: dict[str, Any]) -> str:
    """Format a `quality_report` dict as GitHub-flavored Markdown."""
    lines = [f"### {rep.get('title', 'quality report')}", ""]
    topo = rep.get("topology")
    if topo:
        lines.append("#### Topology & Bridge Cutting")
        lines.append("| Metric | Value |")
        lines.append("|---|---:|")
        if "betti_before" in topo and "betti_after" in topo:
            bb, ba, bd = topo["betti_before"], topo["betti_after"], topo.get("betti_delta", {})
            lines.append(
                f"| Betti `(b0, b1, b2)` | `({bb['b0']}, {bb['b1']}, {bb['b2']}) -> ({ba['b0']}, {ba['b1']}, {ba['b2']})` (`delta={bd.get('db0', 0):+d}, {bd.get('db1', 0):+d}, {bd.get('db2', 0):+d}`) |"
            )
        if "voxels_cut" in topo:
            pct = f" (`{topo['pct_fg_cut']:.4f}%` FG)" if "pct_fg_cut" in topo else ""
            lines.append(f"| Cut voxels | `{topo['voxels_cut']}`{pct} |")
        if "n_unique_cut_components" in topo:
            lines.append(f"| Unique cut components | `{topo['n_unique_cut_components']}` |")
        if "n_block_cuts_with_halo" in topo:
            lines.append(f"| Block-summed cuts (with halo) | `{topo['n_block_cuts_with_halo']}` |")
        if "sdice" in topo:
            lines.append(f"| `SDice` (vs `{topo['metrics_vs']}`) | `{topo['sdice']:.4f}` |")
            lines.append(f"| `VOI_total` / `VOI_score` | `{topo['voi_total']:.4f}` / `{topo['voi_score']:.4f}` |")
            lines.append(f"| `TopoScore` / `Total` | `{topo['topo_score']:.4f}` / `{topo['total_score']:.4f}` |")
        lines.append("")

    dh = rep.get("dehaze")
    if dh:
        lines.append("#### Helmholtz De-Hazing")
        lines.append("| Metric | Value |")
        lines.append("|---|---:|")
        for label, key in (
            ("Mode / Coord", None),
            ("`sigma_z`", "sigma_z"),
            ("`applied_scale`", "applied_scale"),
            ("`DC` ratio", "dc_ratio"),
            ("Backend", "backend"),
        ):
            if label == "Mode / Coord":
                lines.append(f"| Mode / Coord | `{dh.get('mode')}` / `{dh.get('coord')}` |")
            elif key and key in dh:
                lines.append(f"| {label} | `{dh[key]}` |")
        if "mineral_overshoot" in dh:
            ov = dh["mineral_overshoot"]
            lines.append(f"| Overshoot (`{ov['kind']}`) | `{ov['overshoot_pct']:.2f}%` |")
        lines.append("")

    surf = rep.get("surface")
    if surf:
        lines.append("#### Surface Audit")
        lines.append("| Metric | Value |")
        lines.append("|---|---:|")
        for k in ("k50", "k95", "tot_area_cm2", "cliff_frac", "dropout_before_pct", "dropout_after_pct"):
            if k in surf:
                lines.append(f"| `{k}` | `{surf[k]}` |")
        lines.append("")

    lines.append("#### Diagnosis")
    for d in rep.get("diagnoses", []):
        lines.append(f"- **`[{d['severity'].upper()}] {d['code']}`**: {d['message']} _{d['recommendation']}_")
    return "\n".join(lines)


def report_to_json(rep: dict[str, Any], *, indent: int = 2) -> str:
    """Serialize a `quality_report` dict cleanly to JSON."""
    return json.dumps(rep, indent=indent, default=_json_default)
