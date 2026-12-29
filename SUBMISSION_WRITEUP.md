# Monthly Progress Prize Submission

## Title
**`vesuvius-cpu-turbo`: Open-Source Cross-Platform CPU Toolkit (Linux/macOS/Windows) for Multi-GB Scroll Streaming, Geodesic Seam Healing, 3D Cubical Topology & Bridge Cutting, Anisotropic EWA Pullback, Invariant 3D Descriptors, and Calibrated Null Testing**

## Summary
Working with Herculaneum scroll scans and `.tifxyz` surface meshes at scale creates four recurring engineering bottlenecks—particularly on commodity hardware:
1. **Memory pressure and `mmap` failures** when inspecting multi-GB uncompressed `.tifxyz` strip-TIFFs (`x.tif`, `y.tif`, `z.tif`).
2. **Seam cliffs, illumination banding, and anisotropic stretch** that distort surface geometry and degrade downstream analysis.
3. **Microscopic inter-sheet bridges** that collapse otherwise high-overlap 3D surface segmentations under topological metrics (`TopoScore` and `VOI_score`).
4. **Lack of fast, label-free null controls** to separate structured text-line or ink-like signals from fibers, cracks, and noise without committing GPU time.

**`vesuvius-cpu-turbo`** is an MIT-licensed, pure-CPU library bundling **9 native C/OpenMP kernels**, C source code with a **portable 3-backend FFT header (`vct_fft.h`: `oneMKL` → `FFTW3` → built-in zero-dependency C99 Cooley-Tukey / Bluestein FFT)**, prebuilt Windows x64 DLLs, a cross-platform `build_native.py` (`gcc`, `clang`, `icx`, or `cl`), standalone tests, reproducible benchmarks, and three real-data visual validation plates (`assets/`).

Verified end-to-end (`ALL_9_SUITES_PASS`, including OME-Zarr v3 + VC3D `.tifxyz` + `vesuvius-turbo` CLI) on **both** Windows 11 (`icx 2025.2 + oneMKL 2025.2`, and `VCT_FFT=builtin`) **and** Linux (`Ubuntu 24.04 / WSL2, gcc 13.3.0`, zero Intel / MKL / FFTW — linking only `libm`, `libgomp`, `libc`).

## Visual Highlights
- **`assets/fig1_geoseam_real_ct.png`** — On real 116 keV `PHerc. 800` (`2048 x 2048`, `8.64 um/voxel`), `geoseam_heal_3d` tracks the undulating sheet across dropout bands in `1.20 s` CPU (`463 MB/s`), cutting shared-threshold low-intensity dropout (`CT < 52.0`) from `9.84%` to `1.05%` (`9.4x` reduction).
- **`assets/fig2_morse_bridge.png`** — On a 5-sheet 16-bridge benchmark, `morse_bridge_cut_3d` severs exactly `16` index-1 saddle voxels (`b0 = 1 -> 5`, `b1 = 12 -> 0`, `TopoScore = 0.4000 -> 1.0000`, `Total = 0.5791 -> 0.9985`) with `0 / 0 / 0` false cuts on clean/punctured/torn controls; on real 116 keV `PHerc. 0490A` (`128^3`), `b1` handles drop from `4,959` to `4,053` (`-906`, `4.166%` FG).
- **`assets/fig3_edgesnap_real_greek.png`** — On public `PHerc. Paris 4` (`9.6 um/voxel`), `ct_edgesnap` restores a `sigma = 4.0 px` blurred ink field in `57 ms` CPU (`BF1@0.45 = 0.9943 -> 0.9995`, `Dice = 0.9839 -> 0.9882`, `MAE = 0.0280 -> 0.0171`, `0.00e+00` blank drift).

## Modules & Benchmarks (4 OpenMP Threads, Intel Core i5-13600KF)

| Module | Capability | Windows (`icx + oneMKL`) | Linux (`gcc 13.3.0`, built-in FFT) |
|---|---|---:|---:|
| `sieve` | Fast `uint8` CT screening, artifact gate, conformal recall quantiles | `11,056.6 MB/s` (`3.13 ms` / `33x1024^2`) | `10,378.5 MB/s` (`3.33 ms`) |
| `geoseam_heal` + `fresnel_lock` | 3D geodesic seam healing, chiral surface lock, cubic reslicing | `921.2 MB/s` (`37.56 ms` / `33x512^2`) | `1,091.6 MB/s` (`31.70 ms`) |
| `metric_pullback` | Jacobian-aware anisotropic EWA `SL(2, R)` & RK2 pullback | `3,455.2 patches/s` (`0.289 ms` / `256^2`) | `3,326.7 patches/s` (`0.301 ms`) |
| `orthnull_edgesnap` | 3D Hermitian phase-randomized chiral null (`PSD err <= 4.62e-07`, blank drift `0.00`) | `135.0 vols/s` (`7.41 ms` / `23x256^2`) | `33.0 vols/s` (`30.27 ms`) |
| `greek_comb` | Rotation-invariant periodic text-line/column detector (Bessel-$K_1$, null `1.64`, sig `19.72`) | `35.4 sheets/s` (`28.27 ms` / `512^2`) | `24.7 sheets/s` (`40.56 ms`) |
| `scatter_relief` | 11-ch Morlet scattering + 3D relief (`pol err <= 1.50e-07`, `1000x` gain `<= 1.29e-05`) | `72.4 MB/s` (`333.17 ms` / `23x512^2`) | `52.3 MB/s` (`461.32 ms`) |
| `morse_bridge` | Exact 3D cubical Betti, EDT, VOI, Dinic min-cut (`total 0.5791 -> 0.9985`) | `betti`: `156.3 vols/s` (`6.40 ms`); `cut`: `4.8 vols/s` (`208.21 ms`) | `betti`: `179.6 vols/s` (`5.57 ms`); `cut`: `3.7 vols/s` (`270.11 ms`) |
| `stream_metric` | Constant-memory byte-seek strip-TIFF Riemannian metric (`g = J^T J`) streamer | `k50 = 1.0000`, `area_cm2 = 6.225` | `k50 = 1.0000`, `area_cm2 = 6.225` |

## Reproducibility
- **Repository:** https://github.com/revrbe-bot/vesuvius-cpu-turbo
- **License:** MIT
- **Hardware & Environment:** Intel Core i5-13600KF (14c/20t), 64 GB RAM, 4 OpenMP threads, zero GPU — tested on Windows 11 (`icx 2025.2 + oneMKL 2025.2` and `VCT_FFT=builtin`) and Linux Ubuntu 24.04 WSL2 (`gcc 13.3.0`, zero MKL/FFTW)
- **Dependencies:** `numpy`, `scipy`, `tifffile`, `pillow` (no GPU, CUDA, PyTorch, model weights, or private data)
- **Verification:** `python build_native.py && python tests/test_smoke_and_invariants.py` (`ALL_9_SUITES_PASS`) and `python benchmarks/run_benchmarks.py`

---

## Short Discord Post

> Open-sourced **`vesuvius-cpu-turbo`** (MIT, pure CPU, zero PyTorch/CUDA, **zero mandatory Intel/MKL**) — 9 native C/OpenMP kernels for Herculaneum scroll geometry, topology, triage, and null testing, verified on both **Windows (`icx + oneMKL`)** and **Linux (`Ubuntu 24.04, gcc 13.3.0`, built-in portable FFT)**:
> - **VC3D `.tifxyz` + OME-Zarr CLI (`vesuvius-turbo`):** `survey`, `heal-surface` (minimal-bbox streaming), `cut-bridges` (halo-tiled), `screen`, `edgesnap`, `info` (`pip install -e ".[zarr]"`)
> - **`ct_sieve_u8`** fast `uint8` CT screening (`11.1 GB/s` Win / `10.4 GB/s` Linux, 4 threads) + conformal recall quantiles
> - **`geoseam_heal_3d` + `fresnel_surface_lock`** (`921 MB/s` Win / `1,092 MB/s` Linux) — real `PHerc. 800` dropout drops `9.84% -> 1.05%` (`9.4x`)
> - **`morse_bridge`** (`betti_cubical_3d`: `5.57–6.40 ms / 48x96^2`) — exact 3D cubical homology + homotopy-guarded Dinic min-cut bridge cutter (`TopoScore 0.40 -> 1.00`, `Total 0.579 -> 0.999`, `0` false cuts on clean/punctured/torn controls)
> - **`ewa_pullback_2d`** (`3,327–3,455 patches/s`, `0.30 ms/256^2`) — Jacobian-aware anisotropic `SL(2, R)` pullback
> - **`phase_rand_3d`** exact Hermitian chiral null (`PSD err <= 4.6e-07`, `7.4 ms` MKL / `30.3 ms` built-in FFT) + **`ct_edgesnap`** (`BF1 0.9943 -> 0.9995`, `0.00` blank drift on `PHerc. Paris 4`)
> - **`greek_column_comb`** (Bessel-$K_1$ null threshold) + **`compute_scatter_relief`** (11-ch polarity/gain-invariant 3D descriptor)
>
> Repo: https://github.com/revrbe-bot/vesuvius-cpu-turbo — includes C sources + `vct_fft.h` (`oneMKL` → `FFTW3` → zero-dep C99 FFT), prebuilt Windows DLLs, cross-platform `build_native.py`, 8-suite tests, benchmarks, and real-CT before/after figures.
