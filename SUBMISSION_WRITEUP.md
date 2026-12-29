# Monthly Progress Prize Submission

## Title
**`vesuvius-cpu-turbo`: Open-Source Cross-Platform CPU Toolkit (Linux/macOS/Windows) for Multi-GB Scroll Streaming, Geodesic Seam Healing, 3D Cubical Topology & Bridge Cutting, Anisotropic EWA Pullback, Invariant 3D Descriptors, and Calibrated Null Testing**

## Summary
Working with Herculaneum scroll scans and `.tifxyz` surface meshes at scale creates four recurring engineering bottlenecks—particularly on commodity hardware:
1. **Memory pressure and `mmap` failures** when inspecting multi-GB uncompressed `.tifxyz` strip-TIFFs (`x.tif`, `y.tif`, `z.tif`).
2. **Seam cliffs, illumination banding, and anisotropic stretch** that distort surface geometry and degrade downstream analysis.
3. **Microscopic inter-sheet bridges** that collapse otherwise high-overlap 3D surface segmentations under topological metrics (`TopoScore` and `VOI_score`).
4. **Lack of fast, label-free null controls** to separate structured text-line or ink-like signals from fibers, cracks, and noise without committing GPU time.

**`vesuvius-cpu-turbo` (v0.2.1, MIT)** is designed as a pure-CPU pre/post-processing complement to `villa` and `surface_m7_nnunet`, bundling **9 native C99/OpenMP kernels**, C source code with a **portable 3-backend FFT header (`vct_fft.h`: `oneMKL` → `FFTW3` → built-in zero-dependency C99 Cooley-Tukey / Bluestein FFT)**, a cross-platform `build_native.py` (`gcc`, `clang`, `icx`, or `cl`), standalone unit/invariance tests, reproducible benchmarks, and three real-data visual validation plates (`assets/`). Prebuilt Windows x64 DLLs in `_native/` are optional convenience binaries compiled with Intel oneAPI; running `python build_native.py` rebuilds all 9 libraries identically from source with zero MKL/FFTW dependency.

Verified end-to-end (`ALL_9_SUITES_PASS`, including OME-Zarr v3 + VC3D `.tifxyz` + `vesuvius-turbo` CLI) on **both** Windows 11 (`icx 2025.2 + oneMKL 2025.2`, and `VCT_FFT=builtin`) **and** Linux (`Ubuntu 24.04 / WSL2, gcc 13.3.0`, zero Intel / MKL / FFTW — linking only `libm`, `libgomp`, `libc`).

## Visual Highlights
- **`assets/fig1_geoseam_real_ct.png`** — On real 116 keV `PHerc. 800` (`33 x 2048 x 2048`, `8.64 um/voxel`), `geoseam_heal_3d` tracks the undulating sheet across dropout bands in `0.99 s` CPU (`561 MB/s` RAM-bandwidth bound at `2048^2`, vs `921 MB/s` on L3-resident `512^2`). As an intensity-dropout continuity proxy (`CT < 52.0`, raw p10), low-intensity area drops from **`9.84%` (raw) → `1.54%` (pure 3D tracking, zero equalization) → `1.05%` (tracking + `cliff_aware_heal`)** (`seam cliff fraction = 1.08%`), confirming 94% of the reduction comes from Z-tracking rather than brightness equalization. Panel `(c)` displays the real `x-z` cross-section (`~7.4x` vertical stretch: `0.29 mm` depth vs `17.7 mm` width).
- **`assets/fig2_morse_bridge.png`** — On synthetic 5-sheet benchmarks, `morse_bridge_cut_3d` cleanly separates both **1x1 thin bridges** (`16` voxels removed, dilated 1 px in `(b)` for visibility; `b0 = 1 -> 5`, `b1 = 12 -> 0`, `TopoScore = 0.4000 -> 1.0000`, `Total = 0.5791 -> 0.9985`) and **2x2 thick bridges** (`64` voxels removed; `b0 = 1 -> 5`, `b1 = 12 -> 0`, `SurfaceDice@1.5 = 0.9988 -> 0.9992`, `Total = 0.5780 -> 0.9950`) with `0 / 0 / 0` false cuts on clean/punctured/torn controls. On a mineral-free slice of real 116 keV `PHerc. 0490A` (`128^3`, 3D Hessian planar-sheetness mask, FG density `11.69%` = `245,143` voxels), `morse_bridge_cut_3d` removes **`3,334` voxels (`1.36%` of FG, `661` cuts) in `549 ms`**, cutting `b1` handles from `4,681` to `3,892` (`-789`).
- **`assets/fig3_edgesnap_real_greek.png`** — Controlled PSF-restoration check on public `PHerc. Paris 4` (`9.6 um/voxel`): `ct_edgesnap` restores a `sigma = 4.0 px` blurred ink mask in `57 ms` CPU (`BF1@0.45 = 0.9943 -> 0.9995`, `Dice = 0.9839 -> 0.9882`, `MAE = 0.0280 -> 0.0171`, `0.00e+00` blank drift). See the real unblurred noisy-map ablation below for behavior on actual neural detector outputs.

## Real-Scroll Validation (100% CPU-Only, `OMP_NUM_THREADS=4`)
Exact evaluations on public, non-reserved scroll data (zero GPU, zero private evaluation data):
- **`geoseam_heal_3d` tracking-only vs. equalized (`PHerc. 800`, `33 x 2048 x 2048`):** Shared-threshold `CT < 52.0` dropout: `9.84%` raw (median `105.0`) → `1.54%` tracking-only (median `122.25`) → `1.05%` tracking + `cliff_aware_heal` (median `123.02`), `cliff_frac = 1.08%`, `1.28 s` / `434 MB/s` (cold pass; `0.99 s` / `561 MB/s` warm in `fig1`).
- **`morse_bridge_cut_3d` exact accounting vs. small-component removal (`PHerc. 0490A`, `128^3`, `2,097,152` voxels):**
  - *Raw intensity threshold (`FG density = 30.0%`, `629,146` vox):* `b1` drops `4,959 -> 4,053` (`-906`), removing `26,209` vox (`4.166%` of FG, `1,770` cuts, `1,849 ms`). A small-component baseline (`>= 64` vox) removes `10,143` vox (`1.612%` of FG) and reduces `b0` (`1,851 -> 47`) while barely changing `b1` (`4,959 -> 4,946`, `-13`). Running `morse_bridge_cut_3d` *after* small-component removal cuts `25,847` vox (`4.176%` of remaining FG) and removes `-891` additional `b1` handles (`4,946 -> 4,055`), showing orthogonality to component filtering.
  - *3D Hessian planar-sheetness mask (`FG density = 11.69%`, `245,143` vox, `>= 64` vox):* `b1` drops `4,681 -> 3,892` (`-789`), removing `3,334` vox (`1.360%` of FG, `661` cuts, `507–549 ms` — `3.6x` faster and `7.9x` fewer removed voxels than raw thresholding). Remaining `b1` handles are dominated by inner pinholes and multi-voxel junctions not targeted by local bridge cuts.
- **`ct_edgesnap` on real unblurred noisy Argus V3 output (`PHerc. 0139`, `6 x 512^2`, `9.362 um/voxel`, `959 ms`):**
  - Raw Argus V3: `AUC = 0.8771`, `AP = 0.9066`, `Dice@0.5 = 0.8269`, `BF1@0.5 = 0.1980`.
  - Unguided RL + shock-TV (`ct_guide=None, snap_strength=0`): `AUC = 0.8774`, `AP = 0.9070`, `Dice = 0.8266`, `BF1 = 0.1995`, blank drift `0.000000`, noisy `[0.20, 0.45]` fiber-FP drift `0.003034`.
  - CT-guided `ct_edgesnap`: `AUC = 0.8773`, `AP = 0.9069`, `Dice = 0.8264`, `BF1 = 0.1977`, blank drift `0.000000`, noisy `[0.20, 0.45]` fiber-FP drift `0.003302`.
  - *Takeaway:* On already-sharp neural maps, `ct_edgesnap` is essentially neutral and non-hallucinating (`0.000000` blank drift, `0.0033` fiber-FP drift); its primary gain is controlled PSF deblurring (`fig3`).
- **`greek_column_comb` real fiber-null check (`PHerc. 0139`, `12` tiles `768^2` = `7.19 mm`, `thr_joint = 3.134`):** Raw periodic CT fibers triggered **`0/12` false positives** (`z_joint` median `0.95`). With default conservative settings (`alpha_null = 0.001, safety_mult = 1.28`), `7.19 mm` text sub-crops (`z_joint` median `1.35`, range `0.59–1.85`) and a single `2000 x 2200` `PHerc. 0841` map (`z_joint = 2.13`) remain below threshold, indicating multi-column (`> 1 cm`) context is needed to clear the conservative Bessel-K1 gate.
- **`compute_scatter_relief` 11-ch linear ridge probe (held-out `PHerc. 0139` & cross-scroll `PHerc. 0139 -> PHerc. 0009B`, `8.64 um/116 keV`):** Held-out `PHerc. 0139` AUC `0.4782` (raw mid-slice best `0.5353`); cross-scroll `PHerc. 0139 -> PHerc. 0009B` AUC `0.5550` (identical in forward & reverse order due to polarity invariance; raw mid-slice best `0.5485`). *Takeaway:* The polarity-invariant descriptor alone carries only weak linear ink separability and should complement signed/chiral features rather than replace neural ink detectors.

## Modules & Benchmarks (4 OpenMP Threads, Intel Core i5-13600KF)

Synthetic throughput benchmarks (`python benchmarks/run_benchmarks.py`):

| Module | Capability | Windows (`icx + oneMKL`) | Linux (`gcc 13.3.0`, built-in FFT) |
|---|---|---:|---:|
| `sieve` | Fast `uint8` CT screening, artifact gate, conformal recall quantiles | `11,056.6 MB/s` (`3.13 ms` / `33x1024^2`) | `10,378.5 MB/s` (`3.33 ms`) |
| `geoseam_heal` + `fresnel_lock` | 3D geodesic seam healing, chiral surface lock, cubic reslicing | `921.2 MB/s` (`37.56 ms` / `33x512^2`) | `1,091.6 MB/s` (`31.70 ms`) |
| `metric_pullback` | Jacobian-aware anisotropic EWA `SL(2, R)` & RK2 pullback | `3,455.2 patches/s` (`0.289 ms` / `256^2`) | `3,326.7 patches/s` (`0.301 ms`) |
| `orthnull_edgesnap` | 3D Hermitian phase-randomized chiral null (`PSD err <= 4.62e-07`, blank drift `0.00`) | `135.0 vols/s` (`7.41 ms` / `23x256^2`) | `33.0 vols/s` (`30.27 ms`) |
| `greek_comb` | Rotation-invariant periodic text-line/column detector (Bessel-K1; synthetic null `1.64`, sig `19.72`) | `35.4 sheets/s` (`28.27 ms` / `512^2`) | `24.7 sheets/s` (`40.56 ms`) |
| `scatter_relief` | 11-ch Morlet scattering + 3D relief (invariance: pol `<= 1.50e-07`, `1000x` gain `<= 1.29e-05`) | `72.4 MB/s` (`333.17 ms` / `23x512^2`) | `52.3 MB/s` (`461.32 ms`) |
| `morse_bridge` | Exact 3D cubical Betti, EDT, VOI, Dinic min-cut (synthetic 1x1 `0.5791 -> 0.9985`, 2x2 `0.5780 -> 0.9950`) | `betti`: `156.3 vols/s` (`6.40 ms`); `cut`: `4.8 vols/s` (`208.21 ms`) | `betti`: `179.6 vols/s` (`5.57 ms`); `cut`: `3.7 vols/s` (`270.11 ms`) |
| `stream_metric` | Constant-memory byte-seek strip-TIFF Riemannian metric (`g = J^T J`) streamer | `k50 = 1.0000`, `area_cm2 = 6.225` | `k50 = 1.0000`, `area_cm2 = 6.225` |

## Reproducibility
- **Repository:** https://github.com/revrbe-bot/vesuvius-cpu-turbo
- **License:** MIT
- **Hardware & Environment:** Intel Core i5-13600KF (14c/20t), 64 GB RAM, 4 OpenMP threads, zero GPU — tested on Windows 11 (`icx 2025.2 + oneMKL 2025.2` and `VCT_FFT=builtin`) and Linux Ubuntu 24.04 WSL2 (`gcc 13.3.0`, zero MKL/FFTW)
- **Dependencies:** `numpy`, `scipy`, `tifffile`, `pillow` (optional `zarr>=2.16` for OME-Zarr CLI; no GPU, CUDA, PyTorch, model weights, or private data)
- **Verification:** `python build_native.py && python tests/test_smoke_and_invariants.py` (`ALL_9_SUITES_PASS`) and `python benchmarks/run_benchmarks.py`
