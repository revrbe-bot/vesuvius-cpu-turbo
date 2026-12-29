# vesuvius-cpu-turbo

A pure-CPU OpenMP/AVX2 toolkit for Herculaneum scroll geometry, streaming metric surveys, seam healing, Huber-damped Helmholtz de-hazing, 3D cubical topology & homotopy-guarded bridge cutting, invariant 3D structural descriptors, and calibrated null testing. Designed as a pure-CPU pre/post-processing complement to `villa` and `surface_m7_nnunet`.

Designed to build and run on standard **Linux, macOS, and Windows** x86-64/ARM64 CPUs with **zero GPU, CUDA, PyTorch, or mandatory Intel/MKL dependency**.

- **License:** MIT (`LICENSE`)
- **Runtime:** 100% CPU-only (`numpy`, `scipy`, `tifffile`, `pillow`)
- **Native Kernels:** 10 C/OpenMP kernels (`vesuvius_cpu_turbo/csrc/`), using a portable 3-backend FFT header (`vct_fft.h`: Intel `oneMKL` → `FFTW3` → built-in zero-dependency C99 Cooley-Tukey / Bluestein FFT)

---

## Visual Results (100% CPU-Only)

![Geodesic surface locking and seam equalization on real 116 keV Herculaneum micro-CT (PHerc. 800)](assets/fig1_geoseam_real_ct.png)

![Homotopy-guarded 3D Discrete Morse bridge cutting on real surface_m7_nnunet neural masks](assets/fig2_morse_bridge.png)

![Zero-hallucination CT-anchored stroke sharpening on real Herculaneum Greek ink (PHerc. Paris 4)](assets/fig3_edgesnap_real_greek.png)

![Huber-damped Helmholtz de-hazing factorial ablation, paired PHerc. 0139 recovery, and downstream neural transfer](assets/fig4_helmholtz_dehaze.png)

---

## VC3D `.tifxyz` & OME-Zarr End-to-End CLI (`v0.3.0`)

Install optional Zarr support (`zarr>=2.16`, v2/v3 compatible) and invoke the CLI directly on VC3D `.tifxyz` surface directories and OME-Zarr / 3D TIFF / `.npy` volumes:

```bash
pip install -e ".[zarr]"

# Check version, all 10 native libraries, and Zarr availability
vesuvius-turbo info

# 1. Constant-memory Riemannian metric survey on a VC3D .tifxyz surface
vesuvius-turbo survey path/to/segment.tifxyz --step-um 8.64 --json metrics.json

# 2. Stream only the minimal sub-volume from OME-Zarr along a VC3D .tifxyz surface & heal seams
vesuvius-turbo heal-surface scroll.zarr path/to/segment.tifxyz -o healed_slab.zarr --save-mid healed_mid.tif

# 3. Cut inter-sheet bridges in a 3D segmentation mask (halo-tiled for large volumes)
vesuvius-turbo cut-bridges mask.zarr -o clean_mask.zarr --block 64,128,128 --halo 12

# 4. Fast uint8 CPU triage on an OME-Zarr Z-slab
vesuvius-turbo screen scroll.zarr --z-start 0 --z-slices 33 --json screen.json

# 5. Zero-hallucination CT-anchored sharpening on a 2D probability map
vesuvius-turbo edgesnap prob.tif --guide ct_guide.tif -o sharp.tif

# 6. Huber-damped Helmholtz de-hazing (blind sigma_z auto-gate; exact DC=1.000000)
vesuvius-turbo dehaze slab.zarr -o dehazed.zarr --mode deblur --coord slab
vesuvius-turbo dehaze vol.zarr -o topo_clean.zarr --mode topo_tangent --coord isotropic
```

*(Also runnable as `python -m vesuvius_cpu_turbo <command>`. Both `open_volume` and `save_volume` handle `.zarr`, `.tif`/`.tiff`, and `.npy` seamlessly.)*

---

## Modules

| Python Module | Native Library | Description |
|---|---|---|
| `stream_metric` | `libtifxyz_metric` | Constant-memory byte-seek strip-TIFF Riemannian metric (`g = J^T J`) streamer, tile coherence scorer, `uint8` slab sieve, and greedy area-budgeted window selector |
| `fresnel_lock` | `libfresnel_lock` | Self-calibrated Fresnel surface-lock, Catmull-Rom cubic Z-reslicing, and 3-pass box illumination equalization |
| `geoseam_heal` | `libgeoseam_heal` | 3D structure-tensor geodesic surface re-tracker across seams, holes, and steep folds with cliff-aware equalization |
| `metric_pullback` | `libmetric_pullback` | Jacobian-aware anisotropic EWA-prefiltered `SL(2, R)` and RK2 geodesic tangent-plane pullback |
| `orthnull_edgesnap` | `liborthnull_edgesnap` | Support-gated Richardson-Lucy + shock-TV edge sharpener and exact Hermitian 3D phase-randomized chiral null test |
| `greek_comb` | `libgreek_comb` | Rotation-invariant periodic text-line and column detector calibrated with a closed-form Bessel-K1 threshold |
| `scatter_relief` | `libscatter_relief` | 11-channel polarity- and gain-invariant 2nd-order analytic Morlet scattering and 3D structure-tensor relief descriptor |
| `sieve` | `libct_sieve` | Fast `uint8` CT screening features, 2D sheet-artifact gate, and finite-sample conformal recall quantiles |
| `morse_bridge` | `libmorse_bridge` | Exact 3D cubical Betti numbers (`26-FG / 6-BG`), Felzenszwalb-Huttenlocher 3D EDT, foreground VOI, `0.30*Topo + 0.35*SDice + 0.35*VOI` surface metric, and homotopy-guarded local Dinic min-cut bridge cutting |
| `helmholtz_dehaze` | `libhelmholtz_dehaze` | Two-mode Huber-damped Helmholtz de-hazing (`mode="deblur"` fast streaming; `mode="topo_tangent"` with squared Westin planarity `c_p^2`-gated sheet-tangent diffusion), optional log-domain outlier compression, zero-air-guarded blind `sigma_z` auto-gate, exact `DC = 1.000000`, plus portable `wiener_iso_3d` baseline (`vct_fft.h`) |
| `zarr_io` | — | Optional OME-Zarr (v2/v3), 3D TIFF, `.npy`, and VC3D `.tifxyz` streaming sub-volume sampler + halo-tiled bridge cutting (`vesuvius-turbo` CLI) |

> **Coordinate convention for `helmholtz_dehaze_3d`:** Use `coord="isotropic"` (`alpha_z == alpha_xy`) for general isotropic 3D CT volumes where sheets are not aligned with the `z`-axis. `coord="slab"` (`alpha_z > alpha_xy`) applies specifically to normal-aligned slabs (e.g., sampled along a `.tifxyz` surface). Setting `log_compress > 0` enables *optional log-domain outlier compression* purely to damp high-attenuation mineral spikes.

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

### Hardware & Build Environments

- **CPU:** Intel Core i5-13600KF (14 cores / 20 threads), 64 GB RAM (`OMP_NUM_THREADS=4`, zero GPU)
- **Windows:** Windows 11 x64, Intel oneAPI `icx 2025.2` + `oneMKL 2025.2`, Python 3.12 (also verified with `VCT_FFT=builtin`) — `ALL_10_SUITES_PASS`
- **Linux (WSL2):** Ubuntu 24.04 x86_64, `gcc 13.3.0`, built-in zero-dependency FFT (`ldd` links only `libm.so.6`, `libgomp.so.1`, `libc.so.6`), Python 3.12 — `ALL_10_SUITES_PASS`

---

## Installation & Quickstart

```bash
# Install package
pip install -e .

# Build native libraries (auto-detects compiler and FFT backend)
#   Linux/macOS: gcc -> clang -> icx | FFT: oneMKL -> FFTW3 -> built-in C99 FFT
#   Windows:     icx -> gcc -> clang -> cl | FFT: oneMKL -> built-in C99 FFT
#   (Prebuilt Windows x64 DLLs in _native/ are optional Intel oneAPI convenience binaries;
#    running build_native.py rebuilds identically from source with zero MKL/FFTW.)
python build_native.py

# Optional: force zero-dependency built-in FFT backend
VCT_FFT=builtin python build_native.py

# Run test suite (10 suites: invariance, topology, Helmholtz gates, null controls, Zarr/VC3D I/O, and CLI)
python tests/test_smoke_and_invariants.py

# Run throughput benchmarks
python benchmarks/run_benchmarks.py
```

```python
import vesuvius_cpu_turbo as vct

# 1. Constant-memory Riemannian metric survey on uncompressed strip-TIFF .tifxyz meshes
metrics = vct.stream_tifxyz_metric("path/to/tifxyz", step_vox_um=8.64)

# 2. Fast uint8 CT screening
sieve = vct.ct_sieve_u8(slab_u8, tile=256, step=256)

# 3. 3D geodesic seam healing and chiral surface lock
geo = vct.geoseam_heal_3d(slab_f32, use_chiral=True, return_healed_mid=True)

# 4. Huber-damped Helmholtz de-hazing (blind sigma_z gate; isotropic vs slab coord)
clean, hh_meta = vct.helmholtz_dehaze_3d(slab_f32, mode="deblur", coord="slab", return_meta=True)
topo_clean = vct.helmholtz_dehaze_3d(vol_f32, mode="topo_tangent", coord="isotropic")

# 5. Anisotropic EWA tangent-plane pullback
rectified = vct.ewa_pullback_2d(sheet_2d, g00=4.0, g01=0.0, g11=1.0)

# 6. 11-channel polarity- and gain-invariant 3D structural descriptor
features = vct.compute_scatter_relief(slab_f32[5:28], env_sig=14.0)

# 7. Exact Hermitian 3D phase-randomized surrogate for null testing
surrogate = vct.phase_rand_3d(slab_f32[5:28], seed=1)

# 8. Periodic text-line and column detection with Bessel-K1 null threshold
comb = vct.greek_column_comb(ink_map, pixel_size_um=140.0)

# 9. Exact 3D cubical homology & homotopy-guarded bridge cutting
healed_mask, stats = vct.morse_bridge_cut_3d(sheet_mask_u8, field_f32)
score = vct.surface_metrics_3d(gt_mask_u8, healed_mask, tau=1.5)
```

---

## Verified Properties (Synthetic Unit & Invariance Tests — `tests/test_smoke_and_invariants.py`)

Verified across **Windows (`icx + oneMKL`)**, **Windows (`VCT_FFT=builtin`)**, and **Linux (`Ubuntu 24.04 / WSL2, gcc 13.3.0, zero MKL/FFTW`)**:

- `stream_tifxyz_metric`: flat-sheet recovery `k50 = 1.0000`, `area_cm2 = 6.225` (expected `~6.262`)
- `phase_rand_3d`: 3D Hermitian power-spectrum relative error `4.62e-07` (`oneMKL`) / `2.52e-07` (Windows built-in) / `2.94e-07` (Linux `gcc` built-in)
- `ct_edgesnap`: zero drift (`0.00e+00`) on blank inputs
- `greek_column_comb`: synthetic noise null gate `detected = False` (`z = 1.64`); synthetic periodic text-line signal `detected = True` (`z = 19.72`)
- `compute_scatter_relief`: polarity invariance `0.00e+00` (Windows) / `1.12e-08` (Linux `gcc` built-in), `1000x` gain invariance `1.14e-05`–`1.29e-05`
- `ct_sieve_u8` & `sheet_gate_batch_u8`: finite-sample conformal recall quantiles and artifact descriptors
- `morse_bridge`: hollow shell `(b0=1, b1=0, b2=1, chi=2)`, clean 5-sheet null `0` false cuts, 1x1 16-bridge separation `total = 0.5791 -> 0.9985` (`topo_score = 1.0000`, exact `16` voxels cut), and 2x2 16-bridge stress test `total = 0.5780 -> 0.9950` (`topo_score = 1.0000`, exact `64` voxels cut)
- `helmholtz_dehaze`: pure-noise and zero-air exact identity (`0.0` max abs diff), Paganin-blurred phantom auto-fire (`scale = 0.232`), `DC = 1.000000`, mineral overshoot `0.0%` vs isotropic Wiener `54.0%` *(unit-test phantom at `scale = 0.232`; compare with the `64x96x96` ablation phantom at `scale = 1.000`: `4.86%` linear / `1.80%` log vs Wiener `59.27%`)*
- `zarr_vc3d_cli`: OME-Zarr group → VC3D `.tifxyz` normal-aligned slab sampling → `geoseam_heal_3d` → halo-ready `cut_bridges_volume` Zarr round-trip (`betti_after = (5, 0, 0)`, `cuts = 16`) + `6/6` CLI subcommands (`info`, `survey`, `heal-surface`, `cut-bridges`, `screen`, `dehaze`)

---

## Real-Scroll Validation (100% CPU-Only, 4 Threads)

- **`morse_bridge_cut_3d` on genuine `scrollprize/surface_m7_nnunet` (`epoch 4000`) 3D masks at `8.64 um/voxel` (`256^3`):**
  - *Unmodified `PHerc. 0490A` (`FG = 13.72%`, `2,302,657` vox):* With `field=prob`, Betti moves `(707, 722, 20) -> (709, 718, 20)` (`74` vox = `0.003%` FG, `7` cuts, `10.57` vox/cut, `SDice = 1.00000`; `small-comp >=64` drops `b0: 707 -> 141`, `b1: -1` only). With `field=None`, `(707, 722, 20) -> (792, 660, 20)` (`3,651` vox = `0.159%` FG, `453` cuts, `SDice = 0.99994`).
  - *Unmodified `PHerc. 0800` (`FG = 16.68%`, `2,798,048` vox):* With `field=prob`, `(213, 187, 3) -> (213, 185, 3)` (`16` vox = `0.001%` FG, `2` cuts, `8.0` vox/cut, `SDice = 1.00000`; `small-comp >=64` drops `b1: 0`). With `field=None`, `(213, 187, 3) -> (253, 173, 3)` (`2,240` vox = `0.080%` FG, `314` cuts).
  - *Bridge-injection stress test on real `m7` sheet geometry (explicitly NOT human GT; `16 x 1x1 + 8 x 2x2` bridges, `field=prob`):* On `PHerc. 0800`, recovers exact reference Betti `(212, 203, 3) -> (213, 187, 3)` (`Total = 0.9576 -> 0.9998`, `TopoScore = 0.9722 -> 1.0000`, `SDice@1.5 = 1.0000`, `VOI_score = 0.9027 -> 0.9993`, `14/24` bridges severed, `32` bridge + `64` sheet vox cut). On fragmented `PHerc. 0490A` (`b0 = 707`), `Total = 0.9988 -> 0.9993` (`Topo = 0.9968 -> 0.9991`, `2/24` severed, `2` bridge + `103` sheet vox cut). Because local Dinic min-cut severs whichever minimal-capacity bottleneck lies inside the cap-guarded ROI, it cuts adjacent lower-probability sheet-wall voxels when those are weaker than a `0.65`-prob injected bridge; on `PHerc. 0800`, the `24` injected bridges added `+16` handles / `-1` component (`(213, 187, 3) -> (212, 203, 3)`), and severing `14/24` bridges plus `2` local necks restored the exact reference Betti triple. *(Note: `fig2 (b, c)` renders representative mid-volume slices `z=70` and `z=128`; the `7` / `2` unmodified `field=prob` cuts occur on other slices in the `256^3` volumes. No human-labeled 3D GT surface volume is freely downloadable without Kaggle auth.)*
  - *Threshold sweep (`0.04 -> 0.01`, `float16` prob):* Identical counts across all four thresholds (`79` vox / `8` cuts on `PHerc. 0490A` in `float16`, vs `74` vox / `7` cuts in `float32`; `16` vox / `2` cuts on `PHerc. 0800`), confirming the geometric homotopy/cap-alignment guard dominates selectivity.
  - *Legacy L3 non-neural Hessian planar-sheetness baseline (`PHerc. 0490A`, `128^3`, `FG = 11.69%`):* `(123, 4681, 101) -> (243, 3892, 98)` (`Δb1 = -789 [-16.9%]`, `3,334` vox = `1.360%` FG, `661` cuts, `~5.04` vox/cut avg).
- **`helmholtz_dehaze_3d` validation (full tables in `SUBMISSION_WRITEUP.md`):**
  - *Paired real `PHerc. 0139` (`pag1000 -> sharp pag0`, `23 x 512^2`):* `mode="deblur"` lifts `pearson_r: 0.8333 -> 0.9083` (Wiener `0.8907`) and `axial_d2_r: 0.8044 -> 0.8388` (Wiener `0.8139`) with `0.000000` drift on `pag0`.
  - *`PHerc. 0800_w3` (`33 x 512^2`, `116 keV`, fixed `FG = 30%`, `σ_z = 0.170`, `scale = 0.736`):* `comb_lin_cp_10_5` (`mode="topo_tangent"`) cuts `b0: 1,543 -> 1,008 (-34.7%)`, `b1: 8,960 -> 6,501 (-27.4% vs raw, -79.5% vs Wiener 31,634)`, `b2: 526 -> 223 (-57.6%)`, while raising axial edge contrast `gz_std: 18.48 -> 23.18 (+25.4%)`. It is explicitly a **contrast-vs-topology Pareto compromise** (versus `tangent_only_cp`, which reaches lower `b1 = 4,715` at softer `gz_std = 16.89`, and on the synthetic phantom where `comb_lin_cp_10_5` lifts `gap1 CNR: 2.01 -> 2.78` while trading slightly lower `gap2/gap3 CNR` vs `raw_paganin`).
  - *Blind `sigma_z` auto-gate:* `sigma_z = 1.4826 * median(|u[z-1] - 2u[z] + u[z+1]| / MAD(u)) / sqrt(6)`, linear ramp `scale = clip((0.265 - sigma_z) / 0.129, 0, 1)` (exact identity when `scale <= 0.02`; e.g., `PHerc. 0800_w3: (0.265 - 0.1701) / 0.129 = 0.736`). Gives exact `0.000000` identity on all 7 sharp/L3/air/noise controls (`pag0`, `pag50`, `PHerc. 0490A L3`, zero-air, `N(0,1)`, low-noise air, unblurred noisy phantom) and auto-fires on all 4 Paganin-blurred scans (`PHerc. 0139 pag1000`, `PHerc. 0800_w3`, `PHerc. 0490A L0`, `PHerc. 0800 L0`).
  - *Gating rigor (non-Paganin `PHerc. 0490B L3`, forced `blind_scale=False`, `FG = 25%`):* Ungated log-tangent smoothing drops `b1: 50,692 -> 13,002` (`3.90x`), whereas `c_p^2`-gated log-tangent gives `114,276` (`2.25x` worse than raw); hence `blind_scale=True` is essential on non-Paganin volumes.
  - *Frozen `surface_m7_nnunet` transfer (`8.64 um`, `256^3`, `scale = 1.000`, zero retraining):* On `PHerc. 0490A L0`, `topo_tangent` reduces fragmentation `b0: 707 -> 607 (-14.1%)`, `b1: 722 -> 601 (-16.8%)`, `b2: 20 -> 17 (-15.0%)` (and `deblur` reduces `b2: 20 -> 11 [-45.0%]`); on `PHerc. 0800 L0`, frozen `m7` prefers raw CT (`b0/b1 = 213/187` vs `245/216` deblur and `235/255` topo).
- **`geoseam_heal_3d` (`PHerc. 800`, `33 x 2048 x 2048`, `8.64 um/voxel`):** Shared-threshold `CT < 52.0` dropout drops `9.84%` (raw) → `1.54%` (pure 3D tracking, zero equalization) → `1.05%` (tracking + `cliff_aware_heal`), input step-discontinuity `cliff_frac = 1.08%`, `0.99–1.28 s` (`434–561 MB/s` RAM-bound at `2048^2`).
- **`ct_edgesnap` (`PHerc. 0139`, unblurred Argus V3, `6 x 512^2`, `tol = 2 px`):** CT-guidance does not beat unguided RL+shock-TV on already-sharp Argus V3 maps (`AUC 0.8771 -> 0.8773` vs `0.8774`, `AP 0.9066 -> 0.9069` vs `0.9070`, `BF1@0.5 0.1980 -> 0.1977` vs `0.1995`); blank drift `0.000000`, noisy `[0.20, 0.45]` fiber-FP drift `0.003302`.
- **`greek_column_comb` (`thr_joint = 3.134`):** Monotone `z_joint` progression: `0.95` (raw CT fibers, `0/12` FP) → `1.35` (`0.72 cm` `PHerc. 0139` sub-crops) → `2.13` (`1.87 x 2.06 cm` `PHerc. 0841`) → `3.134` gate (requires `> 2–5 cm` multi-column context).
- **`compute_scatter_relief` (linear ridge probe, `PHerc. 0139 -> PHerc. 0009B`):** Held-out `PHerc. 0139` AUC `0.4782` (raw mid `0.5353`); cross-scroll `0139 -> 0009B` AUC `0.5550` (identical under reversed Z-stack order `+z vs -z` and polarity inversion `+I vs -I`; raw mid `0.5485`). Linear probe only; nonlinear heads may extract additional Morlet-scattering signal.

---

## Scope & Compliance

Contains zero neural network weights, zero competition evaluation data, and zero scroll-specific training or tuning. Every routine is deterministic, physics/geometry-based, and reproducible on commodity CPU hardware. Figures 1–4 visualize outputs on publicly released Herculaneum scroll scans (`PHerc. 800`, `PHerc. 0490A`, `PHerc. Paris 4`, `PHerc. 0139`).
