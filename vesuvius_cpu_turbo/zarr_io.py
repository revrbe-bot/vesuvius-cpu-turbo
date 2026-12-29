"""Optional OME-Zarr, 3D TIFF, and VC3D `.tifxyz` I/O helpers for `vesuvius-cpu-turbo`.

Core library routines remain zero-Zarr by default; install optional Zarr support via:
    pip install "vesuvius-cpu-turbo[zarr]"
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import tifffile
from scipy import ndimage as ndi

from .fresnel_lock import reslice_cubic
from .geoseam_heal import geoseam_heal_3d
from .morse_bridge import betti_cubical_3d, morse_bridge_cut_3d
from .sieve import ct_sieve_u8

__all__ = [
    "open_volume",
    "save_volume",
    "sample_tifxyz_slab",
    "heal_tifxyz_from_volume",
    "cut_bridges_volume",
    "screen_zarr_volume",
]


def _import_zarr():
    try:
        import zarr  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "Zarr support requires the optional dependency. "
            'Install it with: pip install "vesuvius-cpu-turbo[zarr]"'
        ) from exc
    return zarr


def _is_zarr_path(path: Path) -> bool:
    return path.suffix.lower() == ".zarr" or (path.is_dir() and (
        (path / "zarr.json").exists()
        or (path / ".zarray").exists()
        or (path / ".zgroup").exists()
    ))


def open_volume(path: str | Path, *, level: str = "0") -> Any:
    """Open a 3D volume from an OME-Zarr store, 3D TIFF stack, or `.npy` file.

    Returns a sliceable array-like object (`zarr.Array`, `np.memmap`, or `np.ndarray`)
    without eagerly reading multi-GB Zarr stores into RAM.
    """
    p = Path(path)
    if _is_zarr_path(p):
        zarr = _import_zarr()
        obj = zarr.open(str(p), mode="r")
        if not hasattr(obj, "ndim"):
            key = str(level)
            if key not in obj:
                raise KeyError(f"Pyramid level {key!r} not found in Zarr group {p} (keys: {list(obj.keys())})")
            obj = obj[key]
        return obj
    sfx = p.suffix.lower()
    if sfx in (".tif", ".tiff"):
        return tifffile.imread(str(p))
    if sfx == ".npy":
        return np.load(str(p), mmap_mode="r")
    raise ValueError(f"Unsupported volume format for {p}; expected .zarr, .tif/.tiff, or .npy.")


def save_volume(arr: np.ndarray, path: str | Path, *, chunks: tuple[int, ...] = (64, 64, 64)) -> Path:
    """Save a 2D or 3D array to `.zarr` (v2/v3 compatible), `.tif`/`.tiff`, or `.npy`."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    data = np.ascontiguousarray(arr)
    if p.suffix.lower() == ".zarr":
        zarr = _import_zarr()
        clamped_chunks = tuple(max(1, min(int(c), int(s))) for c, s in zip(chunks, data.shape))
        if hasattr(zarr, "create_array"):
            dst = zarr.create_array(
                str(p),
                shape=data.shape,
                chunks=clamped_chunks,
                dtype=data.dtype,
                overwrite=True,
            )
            dst[...] = data
        else:
            dst = zarr.open(
                str(p),
                mode="w",
                shape=data.shape,
                chunks=clamped_chunks,
                dtype=data.dtype,
            )
            dst[...] = data
        return p
    sfx = p.suffix.lower()
    if sfx in (".tif", ".tiff"):
        tifffile.imwrite(str(p), data)
        return p
    if sfx == ".npy":
        np.save(str(p), data)
        return p
    raise ValueError(f"Unsupported output format for {p}; expected .zarr, .tif/.tiff, or .npy.")


def _to_uint8_slab(arr: np.ndarray) -> np.ndarray:
    if arr.dtype == np.uint8:
        return np.ascontiguousarray(arr)
    if arr.dtype == np.uint16:
        return np.ascontiguousarray(arr >> 8, dtype=np.uint8)
    f = np.asarray(arr, dtype=np.float32)
    sample = f.ravel()[:: max(1, f.size // 200000)]
    lo, hi = np.percentile(sample, (1.0, 99.0))
    if hi <= lo:
        return np.zeros(f.shape, dtype=np.uint8)
    t = np.clip((f - float(lo)) / (float(hi - lo) + 1e-6), 0.0, 1.0)
    return np.ascontiguousarray(np.rint(t * 255.0), dtype=np.uint8)


def sample_tifxyz_slab(
    vol: Any,
    tifxyz_dir: str | Path,
    *,
    depth: int = 33,
    step_vox: float = 1.0,
    crop: tuple[int, int, int, int] | None = None,
    full_res: bool = False,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int, int, int]]:
    """Sample a normal-aligned 3D slab `(depth, H, W)` from `vol` along a VC3D `.tifxyz` surface.

    Reads only the minimal bounding sub-volume required from `vol` so multi-TB OME-Zarr
    scrolls can be processed locally without loading the full scroll into RAM.
    """
    txd = Path(tifxyz_dir)
    if depth < 1:
        raise ValueError(f"depth must be >= 1, got {depth}")
    xs = np.asarray(tifffile.imread(str(txd / "x.tif")), dtype=np.float32)
    ys = np.asarray(tifffile.imread(str(txd / "y.tif")), dtype=np.float32)
    zs = np.asarray(tifffile.imread(str(txd / "z.tif")), dtype=np.float32)
    meta_path = txd / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}

    if crop is not None:
        y0c, y1c, x0c, x1c = crop
        xs = xs[y0c:y1c, x0c:x1c]
        ys = ys[y0c:y1c, x0c:x1c]
        zs = zs[y0c:y1c, x0c:x1c]

    if full_res and "scale" in meta:
        sx, sy = float(meta["scale"][0]), float(meta["scale"][1])
        if 0.0 < sx < 1.0 or 0.0 < sy < 1.0:
            zy = 1.0 / sy if sy > 0.0 else 1.0
            zx = 1.0 / sx if sx > 0.0 else 1.0
            xs = ndi.zoom(xs, (zy, zx), order=1)
            ys = ndi.zoom(ys, (zy, zx), order=1)
            zs = ndi.zoom(zs, (zy, zx), order=1)

    H, W = xs.shape
    valid = np.isfinite(xs) & np.isfinite(ys) & np.isfinite(zs) & ~((xs < 0.0) & (ys < 0.0) & (zs < 0.0))
    if not valid.any():
        raise ValueError(f"No valid coordinates found in {txd}")

    # Replace invalid coordinates with nearest valid values before computing gradients
    # so boundary normals remain finite and clean.
    if not valid.all():
        xs_c = np.where(valid, xs, float(np.median(xs[valid])))
        ys_c = np.where(valid, ys, float(np.median(ys[valid])))
        zs_c = np.where(valid, zs, float(np.median(zs[valid])))
    else:
        xs_c, ys_c, zs_c = xs, ys, zs

    dv_x, du_x = np.gradient(xs_c)
    dv_y, du_y = np.gradient(ys_c)
    dv_z, du_z = np.gradient(zs_c)
    nx = du_y * dv_z - du_z * dv_y
    ny = du_z * dv_x - du_x * dv_z
    nz = du_x * dv_y - du_y * dv_x
    nrm = np.sqrt(nx * nx + ny * ny + nz * nz)
    good_n = (nrm > 1e-6) & valid
    nx = np.where(good_n, nx / np.maximum(nrm, 1e-6), 0.0).astype(np.float32)
    ny = np.where(good_n, ny / np.maximum(nrm, 1e-6), 0.0).astype(np.float32)
    nz = np.where(good_n, nz / np.maximum(nrm, 1e-6), 1.0).astype(np.float32)

    offsets = (np.arange(depth, dtype=np.float32) - float(depth // 2)) * float(step_vox)
    half_span = float(np.max(np.abs(offsets))) + 2.0
    D_vol, H_vol, W_vol = (int(vol.shape[0]), int(vol.shape[1]), int(vol.shape[2]))

    z_min = max(0, int(np.floor(float(zs_c[valid].min()) - half_span)))
    z_max = min(D_vol, int(np.ceil(float(zs_c[valid].max()) + half_span)) + 1)
    y_min = max(0, int(np.floor(float(ys_c[valid].min()) - half_span)))
    y_max = min(H_vol, int(np.ceil(float(ys_c[valid].max()) + half_span)) + 1)
    x_min = max(0, int(np.floor(float(xs_c[valid].min()) - half_span)))
    x_max = min(W_vol, int(np.ceil(float(xs_c[valid].max()) + half_span)) + 1)

    if z_max <= z_min or y_max <= y_min or x_max <= x_min:
        slab = np.zeros((depth, H, W), dtype=np.float32)
        return slab, valid, (z_min, z_max, y_min, y_max, x_min, x_max)

    subvol = np.asarray(vol[z_min:z_max, y_min:y_max, x_min:x_max], dtype=np.float32)
    slab = np.empty((depth, H, W), dtype=np.float32)
    base_z = zs_c - float(z_min)
    base_y = ys_c - float(y_min)
    base_x = xs_c - float(x_min)
    for k, off in enumerate(offsets):
        qz = base_z + off * nz
        qy = base_y + off * ny
        qx = base_x + off * nx
        layer = ndi.map_coordinates(subvol, [qz, qy, qx], order=1, mode="constant", cval=0.0)
        if not valid.all():
            layer = np.where(valid, layer, 0.0)
        slab[k] = layer.astype(np.float32, copy=False)
    return slab, valid, (z_min, z_max, y_min, y_max, x_min, x_max)


def heal_tifxyz_from_volume(
    vol_path: str | Path,
    tifxyz_dir: str | Path,
    *,
    level: str = "0",
    depth: int = 33,
    step_vox: float = 1.0,
    crop: tuple[int, int, int, int] | None = None,
    full_res: bool = False,
    use_chiral: bool = True,
) -> dict[str, Any]:
    """Stream a sub-volume from OME-Zarr/TIFF along a `.tifxyz` surface and run geodesic healing."""
    vol = open_volume(vol_path, level=level)
    slab, valid, bbox = sample_tifxyz_slab(
        vol, tifxyz_dir, depth=depth, step_vox=step_vox, crop=crop, full_res=full_res,
    )
    geo = geoseam_heal_3d(slab, use_chiral=use_chiral, return_healed_mid=True)
    healed_slab = reslice_cubic(slab, geo["z_peak"], full_slab=True)
    if not valid.all():
        healed_slab = np.where(valid[None, :, :], healed_slab, 0.0).astype(np.float32)
    return dict(
        raw_mid=slab[depth // 2],
        healed_mid=geo["healed_mid"],
        healed_slab=healed_slab,
        z_peak=geo["z_peak"],
        z_star=geo["z_star"],
        cliff_frac=float(geo["cliff_frac"]),
        shape=tuple(int(s) for s in slab.shape),
        bbox=bbox,
    )


def cut_bridges_volume(
    mask_path: str | Path,
    *,
    field_path: str | Path | None = None,
    level: str = "0",
    block_size: tuple[int, int, int] = (64, 128, 128),
    halo: int = 12,
    **kwargs: Any,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run homotopy-guarded 3D Morse bridge cutting on a mask volume with optional halo tiling."""
    mask = (np.asarray(open_volume(mask_path, level=level)) != 0).astype(np.uint8)
    field = None if field_path is None else np.asarray(open_volume(field_path, level=level), dtype=np.float32)
    if field is not None and field.shape != mask.shape:
        raise ValueError(f"Field shape {field.shape} does not match mask shape {mask.shape}")

    compute_betti = mask.size <= (256 ** 3)
    b_before = betti_cubical_3d(mask) if compute_betti else None

    D, H, W = mask.shape
    bd, bh, bw = (int(block_size[0]), int(block_size[1]), int(block_size[2]))
    st_struct = np.ones((3, 3, 3), dtype=bool)
    if D <= bd and H <= bh and W <= bw:
        out, st = morse_bridge_cut_3d(mask, field, **kwargs)
        n_blocks = 1
        cut_mask = (mask > 0) & (out == 0)
        n_vcut = int(cut_mask.sum())
        if n_vcut == 0:
            n_unique_cuts = 0
        else:
            _, n_unique_cuts = ndi.label(cut_mask, structure=st_struct)
            n_unique_cuts = int(n_unique_cuts)
        st = dict(st)
        st["n_unique_cut_components"] = n_unique_cuts
        st["n_block_cuts_with_halo"] = int(st["n_accepted"])
        st["n_block_candidates_with_halo"] = int(st["n_candidates"])
    else:
        out = mask.copy()
        n_cand_halo = 0
        n_acc_halo = 0
        n_owned_cuts = 0
        b_max = 0.0
        n_blocks = 0
        h = max(0, int(halo))
        for z0 in range(0, D, bd):
            z1 = min(D, z0 + bd)
            ez0, ez1 = max(0, z0 - h), min(D, z1 + h)
            for y0 in range(0, H, bh):
                y1 = min(H, y0 + bh)
                ey0, ey1 = max(0, y0 - h), min(H, y1 + h)
                for x0 in range(0, W, bw):
                    x1 = min(W, x0 + bw)
                    ex0, ex1 = max(0, x0 - h), min(W, x1 + h)
                    sub_m = np.ascontiguousarray(mask[ez0:ez1, ey0:ey1, ex0:ex1])
                    sub_f = None if field is None else np.ascontiguousarray(field[ez0:ez1, ey0:ey1, ex0:ex1])
                    sub_out, sb = morse_bridge_cut_3d(sub_m, sub_f, **kwargs)
                    iz0, iz1 = z0 - ez0, z1 - ez0
                    iy0, iy1 = y0 - ey0, y1 - ey0
                    ix0, ix1 = x0 - ex0, x1 - ex0
                    out[z0:z1, y0:y1, x0:x1] = sub_out[iz0:iz1, iy0:iy1, ix0:ix1]
                    if not compute_betti:
                        sub_cut = (sub_m > 0) & (sub_out == 0)
                        if sub_cut.any():
                            lbl, n_sub = ndi.label(sub_cut, structure=st_struct)
                            slices = ndi.find_objects(lbl)
                            for cid, sl in enumerate(slices, start=1):
                                if sl is None:
                                    continue
                                cz_loc, cy_loc, cx_loc = np.nonzero(lbl[sl] == cid)
                                cz = float(cz_loc.mean()) + sl[0].start
                                cy = float(cy_loc.mean()) + sl[1].start
                                cx = float(cx_loc.mean()) + sl[2].start
                                if iz0 <= cz < iz1 and iy0 <= cy < iy1 and ix0 <= cx < ix1:
                                    n_owned_cuts += 1
                    n_cand_halo += int(sb["n_candidates"])
                    n_acc_halo += int(sb["n_accepted"])
                    b_max = max(b_max, float(sb["bridgeness_max"]))
                    n_blocks += 1
        cut_mask = (mask > 0) & (out == 0)
        n_vcut = int(cut_mask.sum())
        if n_vcut == 0:
            n_unique_cuts = 0
        elif compute_betti:
            _, n_unique_cuts = ndi.label(cut_mask, structure=st_struct)
            n_unique_cuts = int(n_unique_cuts)
        else:
            n_unique_cuts = int(n_owned_cuts)
        st = dict(
            n_candidates=n_cand_halo,
            n_accepted=n_unique_cuts,
            n_unique_cut_components=n_unique_cuts,
            n_block_cuts_with_halo=n_acc_halo,
            n_block_candidates_with_halo=n_cand_halo,
            n_voxels_cut=n_vcut,
            bridgeness_max=b_max,
        )

    b_after = betti_cubical_3d(out) if compute_betti else None
    st = dict(st)
    st["shape"] = (D, H, W)
    st["n_blocks"] = n_blocks
    st["betti_before"] = b_before
    st["betti_after"] = b_after
    return out, st


def screen_zarr_volume(
    vol_path: str | Path,
    *,
    level: str = "0",
    z_start: int = 0,
    z_slices: int = 33,
    tile: int = 256,
    step: int = 256,
) -> dict[str, Any]:
    """Screen a Z-slab from an OME-Zarr, TIFF, or `.npy` volume with `ct_sieve_u8`."""
    vol = open_volume(vol_path, level=level)
    D = int(vol.shape[0])
    z0 = max(0, min(int(z_start), max(D - 1, 0)))
    z1 = min(D, z0 + max(1, int(z_slices)))
    raw = np.asarray(vol[z0:z1])
    slab_u8 = _to_uint8_slab(raw)
    res = ct_sieve_u8(slab_u8, tile=tile, step=step)
    feats = np.asarray(res["features"])
    return dict(
        shape=tuple(int(s) for s in slab_u8.shape),
        z_range=(z0, z1),
        n_tiles=int(res["n_tiles"]),
        features_shape=tuple(int(s) for s in feats.shape),
        feature_means=[round(float(x), 4) for x in feats.reshape(-1, feats.shape[-1]).mean(axis=0)],
    )
