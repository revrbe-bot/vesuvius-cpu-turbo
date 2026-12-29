# vesuvius-cpu-turbo

A pure-CPU OpenMP/AVX2 toolkit for Herculaneum scroll geometry, streaming metric surveys, seam healing, Huber-damped Helmholtz de-hazing, 3D cubical topology & homotopy-guarded bridge cutting, invariant 3D structural descriptors, and calibrated null testing. Designed as a pure-CPU pre/post-processing complement to `villa` and `surface_m7_nnunet`.

Designed to build and run on standard **Linux, macOS, and Windows** x86-64/ARM64 CPUs with **zero GPU, CUDA, PyTorch, or mandatory Intel/MKL dependency**.

- **License:** MIT (`LICENSE`)
- **Version:** `0.4.0`
- **Runtime:** 100% CPU-only (`numpy`, `scipy`, `tifffile`, `pillow`; optional `zarr>=2.16`)
- **Native Kernels:** 10 C99/OpenMP kernels (`vesuvius_cpu_turbo/csrc/`), using a portable 3-backend FFT header (`vct_fft.h`: Intel `oneMKL` -> `FFTW3` -> built-in zero-dependency C99 Cooley-Tukey / Bluestein FFT)
- **Graceful Fallback:** `import vesuvius_cpu_turbo` never fails on compiler-less machines; `helmholtz_dehaze_3d(mode="deblur")`, `wiener_iso_3d`, `ct_sieve_u8`, and `phase_rand_3d` provide warned pure-NumPy/SciPy fallbacks when native libraries are absent.

---

## Visual Results (100% CPU-Only)

![Geodesic surface locking and seam equalization on real 116 keV Herculaneum micro-CT (PHerc. 800)](assets/fig1_geoseam_real_ct.png)

![Homotopy-guarded 3D Discrete Morse bridge cutting on real surface_m7_nnunet neural masks](assets/fig2_morse_bridge.png)

![Zero-hallucination CT-anchored stroke sharpening on real Herculaneum Greek ink (PHerc. Paris 4)](assets/fig3_edgesnap_real_greek.png)

![Huber-damped Helmholtz de-hazing factorial ablation, paired PHerc. 0139 recovery, and downstream neural transfer](assets/fig4_helmholtz_dehaze.png)

---

## When to Use What (Decision Guide)

```mermaid
flowchart TD
    A["What problem are you hitting?"] --> B["Multi-GB .tifxyz OOM / mmap failure"]
    A --> C["Seam cliffs, jumps, or illumination banding"]
    A --> D["Paganin haze / blurred inter-sheet air gaps"]
    A --> E["Fused sheets / high b1 in 3D mask"]
    A --> F["Soft 2D ink prob map needs crisp edges"]
    A --> G["Need fast CPU triage or null control"]

    B --> B1["stream_tifxyz_metric / vesuvius-turbo survey"]
    C --> C1["geoseam_heal_3d / vesuvius-turbo heal-surface"]
    D --> D1{"Normal-aligned .tifxyz slab?"}
    D1 -->|"Yes"| D2["helmholtz_dehaze_3d(coord='slab', blind_scale=True)"]
    D1 -->|"No (general 3D CT)"| D3["helmholtz_dehaze_3d(coord='isotropic', blind_scale=True)"]
    D2 --> D4["mode='deblur' (fast) or 'topo_tangent' (b1 reduction)"]
    D3 --> D4
    E --> E1["morse_bridge_cut_3d / postprocess_villa_surface (pass prob field!)"]
    F --> F1["ct_edgesnap (zero-drift blank gate)"]
    G --> G1["ct_sieve_u8 / phase_rand_3d / greek_column_comb"]
```

| Symptom / Goal | Recommended Entrypoint | Key Safeguard |
|---|---|---|
| Screen raw `uint8` scroll slabs at ~10 GB/s | `ct_sieve_u8` / `vesuvius-turbo screen` | Conformal lower quantiles (`conformal_lower_q`) |
| Audit a VC3D segment before tracing/ink | `survey_villa_segment` / `vesuvius-turbo survey` | Checks `k50`, `cliff_frac`, dropout, and blind `sigma_z` |
| Fix seam jumps & shading bands on `.tifxyz` | `geoseam_heal_3d` / `vesuvius-turbo heal-surface` | Structure-tensor tracking + `cliff_aware_heal` |
| Reduce Paganin haze without mineral halo spikes | `helmholtz_dehaze_3d` (`mode="deblur"` / `"topo_tangent"`) | Blind `sigma_z` auto-gate + exact `DC = 1.000000` |
| Cut inter-sheet bridges in `surface_m7_nnunet` masks | `morse_bridge_cut_3d` / `postprocess_villa_surface` | Homotopy + cap-alignment Dinic min-cut (`field=prob`) |
| Rectify stretched `.tifxyz` patches | `ewa_pullback_2d` / `rk2_field_pullback_ewa` | Anisotropic EWA prefiltering prevents aliasing |
| Test candidate ink signal vs fibers/noise | `phase_rand_3d` / `orthnull_chiral` / `greek_column_comb` | Exact Hermitian PSD match + Bessel-K1 threshold |
| Inspect metrics & diagnose failures | `quality_report` / `vesuvius-turbo report` | JSON, terminal text, or Markdown with actionable diagnoses |

---

## Flagship Product 1: `morse_bridge_cut_3d` (Topology Cleanup)

Homotopy-guarded 3D Discrete Morse saddle bridge cutting removes microscopic inter-sheet bridges while refusing to tear flat sheets, punctures, or clean stacks. Use `postprocess_villa_surface` as a drop-in step right after `villa` / `surface_m7_nnunet` inference.

```python
import vesuvius_cpu_turbo as vct

# Single-volume Python API (pass soft probability field whenever available)
clean_mask, stats = vct.morse_bridge_cut_3d(mask_u8, prob_f32, bridge_thr=0.04)
rep = vct.quality_report(mask_before=mask_u8, mask_after=clean_mask, cut_stats=stats, field_used=True)
print(vct.format_report_text(rep))

# Drop-in villa / OME-Zarr adapter (halo-tiled, exact n_unique_cut_components)
res = vct.postprocess_villa_surface(
    "m7_mask.zarr",
    prob_path="m7_prob.zarr",
    output_path="m7_clean.zarr",
    block_size=(64, 128, 128),
    halo=12,
)
```

```bash
vesuvius-turbo postprocess m7_mask.zarr --prob m7_prob.zarr -o m7_clean.zarr --format markdown --report-out report.md
```

**Plain-language metric guide:**
- **`b0` (components):** Number of disconnected 26-connected foreground pieces. Cutting a bridge that merged two sheets increases `b0` by `+1`.
- **`b1` (handles / tunnels):** Number of topological loops. Every redundant bridge linking two already-connected sheets adds `+1` to `b1`; cutting it decreases `b1` by `-1`.
- **`b2` (enclosed cavities):** Number of trapped 6-connected air pockets inside foreground. Our homotopy guard requires local `Δb2 = 0` so cavities are not created.
- **`SDice` (Surface Dice @ `tau=1.5` vox):** Boundary overlap within 1.5 voxels. Real `surface_m7_nnunet` runs keep `SDice = 1.00000` with `0.001%–0.003%` FG cut.
- **`VOI` (Variation of Information):** Split/merge clustering error between foreground components (`0.0` is perfect; `VOI_score = exp(-0.5 * VOI_total)` maps it to `[0, 1]`).
- **Halo-tiled cut count (`v0.4.0` fix):** `cut_bridges_volume` sets `stats["n_accepted"] = stats["n_unique_cut_components"]` (26-connected unique cut components inside the stitched output, or owned-centroid deduplicated above `256^3`), while exposing `stats["n_block_cuts_with_halo"]` separately so overlapping halos are never double-counted.

---

## Flagship Product 2: `helmholtz_dehaze_3d` (Paganin De-Hazing)

Two-mode Huber-damped Helmholtz de-hazing sharpens Paganin-blurred inter-sheet air gaps while suppressing high-attenuation mineral halo spikes and preserving exact global brightness (`DC = 1.000000`).

```python
import vesuvius_cpu_turbo as vct

# Fast streaming mode on a normal-aligned .tifxyz slab (default blind_scale=True)
clean_slab, meta = vct.helmholtz_dehaze_3d(slab_f32, mode="deblur", coord="slab", return_meta=True)

# Topology-focused mode on an isotropic 3D CT sub-volume (c_p^2-gated sheet-tangent diffusion)
topo_vol, meta_t = vct.helmholtz_dehaze_3d(vol_f32, mode="topo_tangent", coord="isotropic", return_meta=True)

# Optional log-domain outlier compression for extreme mineral inclusions
log_vol = vct.helmholtz_dehaze_3d(slab_f32, mode="topo_tangent", coord="slab", log_compress=0.55)

rep = vct.quality_report(vol_before=slab_f32, vol_after=clean_slab, dehaze_meta=meta, has_tifxyz=True)
print(vct.format_report_text(rep))
```

```bash
vesuvius-turbo preprocess scroll.zarr --tifxyz-dir seg.tifxyz --mode deblur --coord slab -o slab_clean.zarr --report-out dehaze_report.json
vesuvius-turbo dehaze vol.zarr -o topo_clean.zarr --mode topo_tangent --coord isotropic
```

**Plain-language metric guide:**
- **`sigma_z`:** Blind axial second-derivative smoothness estimate (`~1.00` for white noise, `> 0.28` for sharp `pag0`/`pag50`/non-Paganin `L3`, `~0.04–0.22` for Paganin-blurred scans).
- **`applied_scale`:** Linear gate `clip((0.265 - sigma_z) / 0.129, 0, 1)`. Returns **exact `0.000000` identity** whenever `applied_scale <= 0.02`.
- **`DC` ratio (`mean_out / mean_in`):** Stays at `1.000000` so downstream intensity thresholds and neural normalizers do not shift.
- **`mode="deblur"` vs `mode="topo_tangent"`:** `deblur` maximizes speed and paired `pag1000 -> pag0` correlation (`pearson_r: 0.8333 -> 0.9083`); `topo_tangent` adds Westin squared-planarity `c_p^2`-gated sheet-tangent diffusion as a contrast-vs-topology Pareto compromise (`b1: -27.4%` with `+25.4%` `gz_std` on `PHerc. 0800_w3`).
- **`coord="slab"` vs `coord="isotropic"`:** Use `coord="slab"` (`alpha_z > alpha_xy`) strictly when `z` is aligned with the local sheet normal (e.g., sampled along a `.tifxyz` surface). Use `coord="isotropic"` (`alpha_z == alpha_xy`) for general 3D CT volumes.

---

## Typical Failure Modes & How to Diagnose Them

| Failure Mode | Symptom | Root Cause | Diagnosis & Fix |
|---|---|---|---|
| **Off-surface drift / seam cliffs** | Sudden dark bands, doubled text, or `CT < 52` dropout across a tile edge | Mesh jumps between adjacent wraps or shading shifts across seams | Run `survey_villa_segment` (`cliff_frac > 0.01` warning). Fix with `geoseam_heal_3d` / `vesuvius-turbo heal-surface`. |
| **Paganin haze vs non-Paganin `L3`** | Dehazing does nothing (`applied_scale = 0.0`) or forcing `blind_scale=False` blows up `b1` on `L3` | Non-Paganin / sharp / low-res `L3` volumes lack smooth axial PSF blur (`sigma_z >= 0.265`) | Expected behavior: `quality_report` emits `blind_gate_identity`. **Never** force `blind_scale=False` on `L3` (`c_p^2`-gated smoothing worsens `L3` `b1` `2.25x`). |
| **Thick bridges > `max_cut_area` / `box_r`** | `n_unique_cut_components = 0` or fused regions persist after `morse_bridge_cut_3d` | Bridge cross-section exceeds `max_cut_area=36` or half-box `box_r=5` fails cap separation | `quality_report` logs `zero_cuts_check_thickness`. Inspect `bridgeness_max` vs `bridge_thr`, and raise `box_r`/`max_cut_area` cautiously. |
| **Mineral halo spikes** | Bright ringing halos around metallic inclusions (`overshoot > 15%`) | Un-damped linear deconvolution / isotropic Wiener amplifies sharp peaks (`54–59%` overshoot) | `quality_report` raises `mineral_overshoot_warning`. Use Huber-damped `helmholtz_dehaze_3d` (default `gamma_damp=0.05`) or optional `log_compress=0.55`. |
| **Rotated / compressed `.tifxyz` corners** | `stream_tifxyz_metric` raises format error or sample slab drops corners | Compressed/tiled TIFFs instead of uncompressed float32 strip-TIFFs, or invalid `(-1,-1,-1)`/NaN borders | `survey_villa_segment` catches format errors cleanly and reports them; `sample_tifxyz_slab` masks invalid coordinates before gradient normal computation. |
| **Frozen neural transfer (`surface_m7_nnunet`)** | Dehazing helps one scroll (`PHerc. 0490A L0`) but regresses another (`PHerc. 0800 L0`) | Frozen `m7` was trained strictly on raw CT without dehazing augmentation | Compare raw vs `deblur` vs `topo_tangent` via `postprocess_villa_surface` + `quality_report` before adopting preprocessing for a scroll without retraining. |

---

## VC3D `.tifxyz`, `villa` Adapter & CLI (`v0.4.0`)

Install optional Zarr support (`zarr>=2.16`, v2/v3 compatible) and invoke `vesuvius-turbo` directly on VC3D `.tifxyz` directories and OME-Zarr / 3D TIFF / `.npy` volumes:

```bash
pip install -e ".[zarr]"

# 1. Check version, all 10 native libraries, and Zarr availability
vesuvius-turbo info

# 2. Drop-in villa slab preprocessing (seam heal + blind-gated Helmholtz de-haze)
vesuvius-turbo preprocess scroll.zarr --tifxyz-dir path/to/segment.tifxyz -o slab_clean.zarr --report-out pre.json

# 3. Drop-in villa / surface_m7_nnunet post-processing (halo-tiled bridge cutting + report)
vesuvius-turbo postprocess mask.zarr --prob prob.zarr -o clean_mask.zarr --block 64,128,128 --halo 12

# 4. Standalone quality & failure-mode diagnosis report (text, json, markdown)
vesuvius-turbo report --mask-before mask.zarr --mask-after clean_mask.zarr --field-used --format markdown

# 5. Core single-step commands (carried forward from v0.3.0)
vesuvius-turbo survey path/to/segment.tifxyz --step-um 8.64 --json metrics.json
vesuvius-turbo heal-surface scroll.zarr path/to/segment.tifxyz -o healed_slab.zarr --save-mid healed_mid.tif
vesuvius-turbo cut-bridges mask.zarr -o clean_mask.zarr --block 64,128,128 --halo 12
vesuvius-turbo screen scroll.zarr --z-start 0 --z-slices 33 --json screen.json
vesuvius-turbo edgesnap prob.tif --guide ct_guide.tif -o sharp.tif
vesuvius-turbo dehaze slab.zarr -o dehazed.zarr --mode deblur --coord slab
```

*(Also runnable as `python -m vesuvius_cpu_turbo <command>`. Both `open_volume` and `save_volume` handle `.zarr`, `.tif`/`.tiff`, and `.npy` seamlessly.)*

### Quickstart Examples & Interactive Notebook (`examples/`)
Every script runs out-of-the-box on built-in synthetic data and accepts real public `.zarr` / `.tif` / `.tifxyz` paths via CLI flags:
- `examples/01_cut_bridges_quickstart.py` — `morse_bridge_cut_3d` / `postprocess_villa_surface` + `quality_report`
- `examples/02_helmholtz_dehaze_quickstart.py` — Paganin phantom, pure-noise gate check, overshoot vs Wiener
- `examples/03_heal_tifxyz_zarr_pipeline.py` — `survey_villa_segment` -> `preprocess_villa_slab` -> `quality_report`
- `examples/04_reproduce_public_benchmarks.py` — fast CPU throughput & invariant check (plus optional real-scroll flags)
- `examples/morse_bridge_live_demo.ipynb` — self-contained interactive demo of bridge cutting, Betti/TopoScore/VOI, and halo-tiled cut deduplication

---

## Modules

| Python Module | Native Library | Description |
|---|---|---|
| `stream_metric` | `libtifxyz_metric` | Constant-memory byte-seek strip-TIFF Riemannian metric (`g = J^T J`) streamer, tile coherence scorer, `uint8` slab sieve, and greedy area-budgeted window selector |
| `fresnel_lock` | `libfresnel_lock` | Self-calibrated Fresnel surface-lock, Catmull-Rom cubic Z-reslicing, and 3-pass box illumination equalization |
| `geoseam_heal` | `libgeoseam_heal` | 3D structure-tensor geodesic surface re-tracker across seams, holes, and steep folds with cliff-aware equalization |
| `metric_pullback` | `libmetric_pullback` | Jacobian-aware anisotropic EWA-prefiltered `SL(2, R)` and RK2 geodesic tangent-plane pullback |
| `orthnull_edgesnap` | `liborthnull_edgesnap` | Support-gated Richardson-Lucy + shock-TV edge sharpener and exact Hermitian 3D phase-randomized chiral null test *(pure-NumPy fallback for `phase_rand_3d`)* |
| `greek_comb` | `libgreek_comb` | Rotation-invariant periodic text-line and column detector calibrated with a closed-form Bessel-K1 threshold |
| `scatter_relief` | `libscatter_relief` | 11-channel polarity- and gain-invariant 2nd-order analytic Morlet scattering and 3D structure-tensor relief descriptor |
| `sieve` | `libct_sieve` | Fast `uint8` CT screening features, 2D sheet-artifact gate, and finite-sample conformal recall quantiles *(pure-NumPy fallback for `ct_sieve_u8`)* |
| `morse_bridge` | `libmorse_bridge` | Exact 3D cubical Betti numbers (`26-FG / 6-BG`), Felzenszwalb-Huttenlocher 3D EDT, foreground VOI, `0.30*Topo + 0.35*SDice + 0.35*VOI` surface metric, and homotopy-guarded local Dinic min-cut bridge cutting |
| `helmholtz_dehaze` | `libhelmholtz_dehaze` | Two-mode Huber-damped Helmholtz de-hazing (`mode="deblur"` fast streaming; `mode="topo_tangent"` with squared Westin planarity `c_p^2`-gated sheet-tangent diffusion), optional log-domain outlier compression, zero-air-guarded blind `sigma_z` auto-gate, exact `DC = 1.000000`, plus portable `wiener_iso_3d` baseline *(pure-NumPy/SciPy fallback for `deblur` and `wiener_iso_3d`)* |
| `zarr_io` | — | Optional OME-Zarr (v2/v3), 3D TIFF, `.npy`, and VC3D `.tifxyz` streaming sub-volume sampler + halo-tiled bridge cutting with exact `n_unique_cut_components` |
| `villa_adapter` | — | Drop-in `villa` / VC3D / `surface_m7_nnunet` adapters: `postprocess_villa_surface`, `preprocess_villa_slab`, `survey_villa_segment` |
| `report` | — | Structured `quality_report` generator + JSON/text/Markdown formatters and failure-mode diagnostics |

---

## CPU Benchmarks (4 OpenMP Threads)

Measured with `python benchmarks/run_benchmarks.py` (`CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4`) on an Intel Core i5-13600KF — verified on **both** Windows (`icx + oneMKL`) and Linux (`Ubuntu 24.04 / WSL2, gcc 13.3.0, built-in FFT, zero MKL/FFTW`):

| Function | Input Shape | Windows (`icx + oneMKL`) | Linux (`gcc 13.3.0`, built-in FFT) |
|---|---|---:|---:|
| `ct_sieve_u8` | `33 x 1024 x 1024` `uint8` | `3.29 ms` (`10,510.0 MB/s`) | `3.65 ms` (`9,477.5 MB/s`) |
| `geoseam_heal_3d` | `33 x 512 x 512` `float32` | `55.07 ms` (`628.3 MB/s`) | `35.16 ms` (`984.1 MB/s`) |
| `ewa_pullback_2d` | `256 x 256` `float32` | `0.433 ms` (`2,310.1 patches/s`) | `0.338 ms` (`2,956.6 patches/s`) |
| `greek_column_comb` | `512 x 512` `float32` | `33.45 ms` (`29.9 sheets/s`) | `42.77 ms` (`23.4 sheets/s`) |
| `compute_scatter_relief` | `23 x 512 x 512` `float32` | `507.87 ms` (`47.5 MB/s`) | `482.04 ms` (`50.0 MB/s`) |
| `phase_rand_3d` | `23 x 256 x 256` `float32` | `8.41 ms` (`118.9 vols/s`) | `32.61 ms` (`30.7 vols/s`) |
| `betti_cubical_3d` | `48 x 96 x 96` `uint8` | `6.54 ms` (`152.8 vols/s`) | `7.87 ms` (`127.0 vols/s`) |
| `morse_bridge_cut_3d` | `48 x 96 x 96` `uint8` | `274.57 ms` (`3.6 vols/s`) | `344.30 ms` (`2.9 vols/s`) |
| `helmholtz_dehaze_3d[deblur]` | `128 x 128 x 128` `float32` | `11.62 ms` (`721.9 MB/s`) | `7.26 ms` (`1,155.4 MB/s`) |
| `helmholtz_dehaze_3d[topo_tangent]` | `128 x 128 x 128` `float32` | `382.41 ms` (`21.9 MB/s`) | `203.91 ms` (`41.1 MB/s`) |

*(At full-slab scale `33 x 2048 x 2048` `float32`, `helmholtz_dehaze_3d[deblur]` runs in `284.4 ms` / `1,946.7 MB/s` on 4 threads with `icx`, `DC = 1.000000`.)*

---

## Installation & Quickstart

```bash
# Install package (setup.py compiles native kernels automatically when a C compiler is present,
# and warns cleanly into pure-NumPy/SciPy fallback mode if none is found)
pip install -e ".[zarr]"

# Explicitly build or rebuild all 10 native libraries (auto-detects compiler and FFT backend)
#   Linux/macOS: gcc -> clang -> icx | FFT: oneMKL -> FFTW3 -> built-in C99 FFT
#   Windows:     icx -> gcc -> clang -> cl | FFT: oneMKL -> built-in C99 FFT
python build_native.py

# Force zero-dependency built-in FFT backend (portable wheel build uses VCT_ARCH="")
VCT_FFT=builtin python build_native.py
```

- **macOS OpenMP note:** Prebuilt macOS `arm64` wheels build single-threaded intentionally (no bundled `libomp.dylib`, avoiding runtime clashes with PyTorch/NumPy/SciPy); run `brew install libomp && python build_native.py` locally to enable multi-threaded OpenMP. *(macOS wheels are not yet tested locally.)*
- **Windows performance note:** Windows CI wheels compile with standard MSVC `cl` (zero Intel oneAPI requirement); power-users can run `python build_native.py` with `icx + oneMKL` or `gcc` locally for extra throughput.

```bash
# Run test suites (core 10 invariants + v0.4.0 adapter/report/fallback/halo/examples/notebook)
python tests/test_smoke_and_invariants.py
python tests/test_v040_features.py

# Run throughput benchmarks
python benchmarks/run_benchmarks.py
```

---

## Verified Properties (Synthetic Unit & Invariance Tests)

- `stream_tifxyz_metric`: flat-sheet recovery `k50 = 1.0000`, `area_cm2 = 6.225` (expected `~6.262`)
- `phase_rand_3d`: 3D Hermitian power-spectrum relative error `4.62e-07` (`oneMKL`) / `2.52e-07` (Windows built-in) / `2.94e-07` (Linux `gcc` built-in)
- `ct_edgesnap`: zero drift (`0.00e+00`) on blank inputs
- `greek_column_comb`: synthetic noise null gate `detected = False` (`z = 1.64`); synthetic periodic text-line signal `detected = True` (`z = 19.72`)
- `compute_scatter_relief`: polarity invariance `0.00e+00` (Windows) / `1.12e-08` (Linux `gcc` built-in), `1000x` gain invariance `1.14e-05`–`1.29e-05`
- `ct_sieve_u8` & `sheet_gate_batch_u8`: finite-sample conformal recall quantiles and artifact descriptors
- `morse_bridge`: hollow shell `(b0=1, b1=0, b2=1, chi=2)`, clean 5-sheet null `0` false cuts, 1x1 16-bridge separation `total = 0.5791 -> 0.9985` (`topo_score = 1.0000`, exact `16` voxels cut), and 2x2 16-bridge stress test `total = 0.5780 -> 0.9950` (`topo_score = 1.0000`, exact `64` voxels cut)
- `helmholtz_dehaze`: pure-noise and zero-air exact identity (`0.0` max abs diff), Paganin-blurred phantom auto-fire (`scale = 0.232`), `DC = 1.000000`, mineral overshoot `0.0%` vs isotropic Wiener `54.0%` *(unit-test phantom at `scale = 0.232`; compare with the `64x96x96` ablation phantom at `scale = 1.000`: `4.86%` linear / `1.80%` log vs Wiener `59.27%`)*
- `zarr_vc3d_cli`: OME-Zarr group -> VC3D `.tifxyz` normal-aligned slab sampling -> `geoseam_heal_3d` -> halo-tiled `cut_bridges_volume` Zarr round-trip (`betti_after = (5, 0, 0)`, `cuts = 16`, exact `n_unique_cut_components`) + CLI subcommands

---

## Real-Scroll Validation (100% CPU-Only, 4 Threads)

- **`morse_bridge_cut_3d` on genuine `scrollprize/surface_m7_nnunet` (`epoch 4000`) 3D masks at `8.64 um/voxel` (`256^3`):**
  - *Unmodified `PHerc. 0490A` (`FG = 13.72%`, `2,302,657` vox):* With `field=prob`, Betti moves `(707, 722, 20) -> (709, 718, 20)` (`74` vox = `0.003%` FG, `7` cuts, `10.57` vox/cut, `SDice = 1.00000`). With `field=None`, `(707, 722, 20) -> (792, 660, 20)` (`3,651` vox = `0.159%` FG, `453` cuts, `SDice = 0.99994`).
  - *Unmodified `PHerc. 0800` (`FG = 16.68%`, `2,798,048` vox):* With `field=prob`, `(213, 187, 3) -> (213, 185, 3)` (`16` vox = `0.001%` FG, `2` cuts, `8.0` vox/cut, `SDice = 1.00000`). With `field=None`, `(213, 187, 3) -> (253, 173, 3)` (`2,240` vox = `0.080%` FG, `314` cuts).
  - *Bridge-injection stress test on real `m7` sheet geometry (explicitly NOT human GT; `16 x 1x1 + 8 x 2x2` bridges, `field=prob`):* On `PHerc. 0800`, recovers exact reference Betti `(212, 203, 3) -> (213, 187, 3)` (`Total = 0.9576 -> 0.9998`, `TopoScore = 0.9722 -> 1.0000`, `SDice@1.5 = 1.0000`, `VOI_score = 0.9027 -> 0.9993`, `14/24` bridges severed, `32` bridge + `64` sheet vox cut). On fragmented `PHerc. 0490A` (`b0 = 707`), `Total = 0.9988 -> 0.9993` (`Topo = 0.9968 -> 0.9991`, `2/24` severed, `2` bridge + `103` sheet vox cut). *(No human-labeled 3D GT surface volume is freely downloadable without Kaggle auth.)*
  - *Legacy L3 non-neural Hessian planar-sheetness baseline (`PHerc. 0490A`, `128^3`, `FG = 11.69%`):* `(123, 4681, 101) -> (243, 3892, 98)` (`Δb1 = -789 [-16.9%]`, `3,334` vox = `1.360%` FG, `661` cuts).
- **`helmholtz_dehaze_3d` validation (full tables in `SUBMISSION_WRITEUP.md`):**
  - *Paired real `PHerc. 0139` (`pag1000 -> sharp pag0`, `23 x 512^2`):* `mode="deblur"` lifts `pearson_r: 0.8333 -> 0.9083` (Wiener `0.8907`) and `axial_d2_r: 0.8044 -> 0.8388` (Wiener `0.8139`) with `0.000000` drift on `pag0`.
  - *`PHerc. 0800_w3` (`33 x 512^2`, `116 keV`, fixed `FG = 30%`, `σ_z = 0.170`, `scale = 0.736`):* `mode="topo_tangent"` cuts `b0: 1,543 -> 1,008 (-34.7%)`, `b1: 8,960 -> 6,501 (-27.4% vs raw, -79.5% vs Wiener 31,634)`, `b2: 526 -> 223 (-57.6%)`, while raising axial edge contrast `gz_std: 18.48 -> 23.18 (+25.4%)` (a deliberate contrast-vs-topology Pareto compromise).
  - *Blind `sigma_z` auto-gate:* Exact `0.000000` identity on all 7 sharp/L3/air/noise controls; auto-fires on all 4 Paganin-blurred scans (`PHerc. 0139 pag1000`, `PHerc. 0800_w3`, `PHerc. 0490A L0`, `PHerc. 0800 L0`).
  - *Frozen `surface_m7_nnunet` transfer (`8.64 um`, `256^3`, zero retraining):* On `PHerc. 0490A L0`, `topo_tangent` reduces fragmentation `b0: 707 -> 607 (-14.1%)`, `b1: 722 -> 601 (-16.8%)`, `b2: 20 -> 17 (-15.0%)`; on `PHerc. 0800 L0`, frozen `m7` prefers raw CT (`b0/b1 = 213/187`).
- **`geoseam_heal_3d` (`PHerc. 800`, `33 x 2048 x 2048`, `8.64 um/voxel`):** Dropout (`CT < 52.0`) drops `9.84% -> 1.54%` (tracking-only) `-> 1.05%` (`+ cliff_aware_heal`), `cliff_frac = 1.08%`, `0.99–1.28 s`.
- **`ct_edgesnap` (`PHerc. 0139`, unblurred Argus V3):** Neutral vs unguided RL+shock-TV (`AUC 0.8771 -> 0.8773` vs `0.8774`); blank drift `0.000000`.
- **`greek_column_comb` (`thr_joint = 3.134`):** `0.95` (raw CT fibers, `0/12` FP) -> `1.35` (`0.72 cm` `PHerc. 0139`) -> `2.13` (`1.87 x 2.06 cm` `PHerc. 0841`) -> `3.134` gate.
- **`compute_scatter_relief` (linear ridge probe):** Cross-scroll `0139 -> 0009B` AUC `0.5550` (invariant to `+z/-z` and `+I/-I`; raw mid `0.5485`).

---

## Contributing & Scope

See [CONTRIBUTING.md](CONTRIBUTING.md) for cross-platform build notes, test commands, and good first issues. This repository contains zero neural network weights, zero competition evaluation data, and zero scroll-specific training or tuning. Every routine is deterministic, physics/geometry-based, and reproducible on commodity CPU hardware.
