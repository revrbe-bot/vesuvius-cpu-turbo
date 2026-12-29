# vesuvius-cpu-turbo

A pure-CPU OpenMP/AVX2 toolkit for Herculaneum scroll geometry, streaming metric surveys, seam healing, 3D cubical topology & homotopy-guarded bridge cutting, invariant 3D structural descriptors, and calibrated null testing. Designed as a pure-CPU pre/post-processing complement to `villa` and `surface_m7_nnunet`.

Designed to build and run on standard **Linux, macOS, and Windows** x86-64/ARM64 CPUs with **zero GPU, CUDA, PyTorch, or mandatory Intel/MKL dependency**.

- **License:** MIT (`LICENSE`)
- **Runtime:** 100% CPU-only (`numpy`, `scipy`, `tifffile`, `pillow`)
- **Native Kernels:** 9 C/OpenMP kernels (`vesuvius_cpu_turbo/csrc/`), using a portable 3-backend FFT header (`vct_fft.h`: Intel `oneMKL` → `FFTW3` → built-in zero-dependency C99 Cooley-Tukey / Bluestein FFT)

---

## Visual Results (100% CPU-Only)

![Geodesic surface locking and seam equalization on real 116 keV Herculaneum micro-CT (PHerc. 800)](assets/fig1_geoseam_real_ct.png)

![Homotopy-guarded 3D Discrete Morse bridge cutting and exact cubical surface metrics](assets/fig2_morse_bridge.png)

![Zero-hallucination CT-anchored stroke sharpening on real Herculaneum Greek ink (PHerc. Paris 4)](assets/fig3_edgesnap_real_greek.png)

---

## VC3D `.tifxyz` & OME-Zarr End-to-End CLI (`v0.2.1`)

Install optional Zarr support (`zarr>=2.16`, v2/v3 compatible) and invoke the CLI directly on VC3D `.tifxyz` surface directories and OME-Zarr / 3D TIFF / `.npy` volumes:

```bash
pip install -e ".[zarr]"

# Check version, all 9 native libraries, and Zarr availability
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
| `zarr_io` | — | Optional OME-Zarr (v2/v3), 3D TIFF, `.npy`, and VC3D `.tifxyz` streaming sub-volume sampler + halo-tiled bridge cutting (`vesuvius-turbo` CLI) |

---

## CPU Benchmarks (4 OpenMP Threads)

Measured with `python benchmarks/run_benchmarks.py` (`CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4`) on an Intel Core i5-13600KF — verified on **both** Windows (`icx + oneMKL`) and Linux (`Ubuntu 24.04 / WSL2, gcc 13.3.0, built-in FFT, zero MKL/FFTW`):

| Function | Input Shape | Windows (`icx + oneMKL`) | Linux (`gcc 13.3.0`, built-in FFT) |
|---|---|---:|---:|
| `ct_sieve_u8` | `33 x 1024 x 1024` `uint8` | `3.13 ms` (`11,056.6 MB/s`) | `3.33 ms` (`10,378.5 MB/s`) |
| `geoseam_heal_3d` | `33 x 512 x 512` `float32` | `37.56 ms` (`921.2 MB/s`) | `31.70 ms` (`1,091.6 MB/s`) |
| `ewa_pullback_2d` | `256 x 256` `float32` | `0.289 ms` (`3,455.2 patches/s`) | `0.301 ms` (`3,326.7 patches/s`) |
| `greek_column_comb` | `512 x 512` `float32` | `28.27 ms` (`35.4 sheets/s`) | `40.56 ms` (`24.7 sheets/s`) |
| `compute_scatter_relief` | `23 x 512 x 512` `float32` | `333.17 ms` (`72.4 MB/s`) | `461.32 ms` (`52.3 MB/s`) |
| `phase_rand_3d` | `23 x 256 x 256` `float32` | `7.41 ms` (`135.0 vols/s`) | `30.27 ms` (`33.0 vols/s`) |
| `betti_cubical_3d` | `48 x 96 x 96` `uint8` | `6.40 ms` (`156.3 vols/s`) | `5.57 ms` (`179.6 vols/s`) |
| `morse_bridge_cut_3d` | `48 x 96 x 96` `uint8` | `208.21 ms` (`4.8 vols/s`) | `270.11 ms` (`3.7 vols/s`) |

### Hardware & Build Environments

- **CPU:** Intel Core i5-13600KF (14 cores / 20 threads), 64 GB RAM (`OMP_NUM_THREADS=4`, zero GPU)
- **Windows:** Windows 11 x64, Intel oneAPI `icx 2025.2` + `oneMKL 2025.2`, Python 3.12 (also verified with `VCT_FFT=builtin`)
- **Linux (WSL2):** Ubuntu 24.04 x86_64, `gcc 13.3.0`, built-in zero-dependency FFT (`ldd` links only `libm.so.6`, `libgomp.so.1`, `libc.so.6`), Python 3.12 — `ALL_9_SUITES_PASS`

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

# Run test suite (9 suites: invariance, topology, null controls, Zarr/VC3D I/O, and CLI)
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

# 4. Anisotropic EWA tangent-plane pullback
rectified = vct.ewa_pullback_2d(sheet_2d, g00=4.0, g01=0.0, g11=1.0)

# 5. 11-channel polarity- and gain-invariant 3D structural descriptor
features = vct.compute_scatter_relief(slab_f32[5:28], env_sig=14.0)

# 6. Exact Hermitian 3D phase-randomized surrogate for null testing
surrogate = vct.phase_rand_3d(slab_f32[5:28], seed=1)

# 7. Periodic text-line and column detection with Bessel-K1 null threshold
comb = vct.greek_column_comb(ink_map, pixel_size_um=140.0)

# 8. Exact 3D cubical homology & homotopy-guarded bridge cutting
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
- `compute_scatter_relief`: polarity invariance `1.50e-07` (`oneMKL`) / `1.40e-08` (Linux `gcc` built-in), `1000x` gain invariance `1.14e-05`–`1.29e-05`
- `ct_sieve_u8` & `sheet_gate_batch_u8`: finite-sample conformal recall quantiles and artifact descriptors
- `morse_bridge`: hollow shell `(b0=1, b1=0, b2=1, chi=2)`, clean 5-sheet null `0` false cuts, 1x1 16-bridge separation `total = 0.5791 -> 0.9985` (`topo_score = 1.0000`, exact `16` voxels cut), and 2x2 16-bridge stress test `total = 0.5780 -> 0.9950` (`topo_score = 1.0000`, exact `64` voxels cut)
- `zarr_vc3d_cli`: OME-Zarr group → VC3D `.tifxyz` normal-aligned slab sampling → `geoseam_heal_3d` → halo-ready `cut_bridges_volume` Zarr round-trip (`betti_after = (5, 0, 0)`, `cuts = 16`) + `5/5` CLI subcommands (`info`, `survey`, `heal-surface`, `cut-bridges`, `screen`)

---

## Real-Scroll Validation (100% CPU-Only, 4 Threads)

- **`geoseam_heal_3d` (`PHerc. 800`, `33 x 2048 x 2048`, `8.64 um/voxel`):** Shared-threshold `CT < 52.0` dropout drops `9.84%` (raw) → `1.54%` (pure 3D tracking, zero equalization) → `1.05%` (tracking + `cliff_aware_heal`), `cliff_frac = 1.08%`, `0.99–1.28 s` (`434–561 MB/s` RAM-bound at `2048^2`).
- **`morse_bridge_cut_3d` (`PHerc. 0490A`, `128^3`, `116 keV`):** On a 3D Hessian planar-sheetness mask (`FG density = 11.69%`, `245,143` vox), removes `3,334` vox (`1.36%` of FG, `661` cuts, `507–549 ms`), lowering `b1` handles `4,681 -> 3,892` (`-789`). On a raw threshold mask (`FG = 30.0%`), `morse_bridge` is orthogonal to small-component removal (`>= 64` vox cuts `b1` by only `-13`, vs `-891` extra after `morse_bridge`).
- **`ct_edgesnap` (`PHerc. 0139`, unblurred Argus V3, `6 x 512^2`):** Essentially neutral and non-hallucinating on real noisy maps (`AUC 0.8771 -> 0.8773`, `AP 0.9066 -> 0.9069`, blank drift `0.000000`, noisy `[0.20, 0.45]` fiber-FP drift `0.003302` vs unguided RL+shock-TV `AUC 0.8774`, `0.003034`).
- **`greek_column_comb` (`PHerc. 0139`, `12 x 768^2`):** `0/12` false positives on raw periodic CT fibers (`z_joint` median `0.95` vs `thr_joint = 3.134`). With conservative defaults, `7.19 mm` sub-crops (`z_joint` median `1.35`) and a `2000 x 2200` `PHerc. 0841` map (`z_joint = 2.13`) stay below threshold, requiring multi-column (`> 1 cm`) context.
- **`compute_scatter_relief` (linear ridge probe, `PHerc. 0139 -> PHerc. 0009B`):** Held-out `PHerc. 0139` AUC `0.4782` (raw mid best `0.5353`); cross-scroll `0139 -> 0009B` AUC `0.5550` (raw mid best `0.5485`) — invariant descriptor alone carries weak linear ink separability and should pair with signed/chiral channels.

---

## Scope & Compliance

Contains zero neural network weights, zero competition evaluation data, and zero scroll-specific training or tuning. Every routine is deterministic, physics/geometry-based, and reproducible on commodity CPU hardware. Figures 1–3 visualize outputs on publicly released Herculaneum scroll scans (`PHerc. 800`, `PHerc. 0490A`, `PHerc. Paris 4`).
