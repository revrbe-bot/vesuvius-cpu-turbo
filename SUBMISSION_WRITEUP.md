# Monthly Progress Prize Submission

## Title
**`vesuvius-cpu-turbo` (`v0.4.0`): Open-Source Cross-Platform CPU Toolkit (Linux/macOS/Windows) for Multi-GB Scroll Streaming, Geodesic Seam Healing, Huber-Damped Helmholtz De-Hazing, 3D Cubical Topology & Bridge Cutting on Real Neural Masks, Anisotropic EWA Pullback, Invariant 3D Descriptors, and Calibrated Null Testing**

## Summary
Working with Herculaneum scroll scans and `.tifxyz` surface meshes at scale creates four recurring engineering bottlenecks—particularly on commodity hardware:
1. **Memory pressure and `mmap` failures** when inspecting multi-GB uncompressed `.tifxyz` strip-TIFFs (`x.tif`, `y.tif`, `z.tif`).
2. **Paganin haze, seam cliffs, illumination banding, and anisotropic stretch** that blur inter-sheet air gaps, distort surface geometry, and induce mineral halo overshoot under naive Wiener filtering.
3. **Microscopic inter-sheet bridges** that collapse otherwise high-overlap 3D surface segmentations under topological metrics (`TopoScore` and `VOI_score`).
4. **Lack of fast, label-free null controls** to separate structured text-line or ink-like signals from fibers, cracks, and noise without committing GPU time.

**`vesuvius-cpu-turbo` (`v0.4.0`, MIT)** is a pure-CPU pre/post-processing complement to `villa` and `surface_m7_nnunet`, bundling **10 native C99/OpenMP kernels**, a **portable 3-backend FFT header (`vct_fft.h`: `oneMKL` → `FFTW3` → built-in zero-dependency C99 Cooley-Tukey / Bluestein FFT)**, a cross-platform `build_native.py` (`gcc`, `clang`, `icx`, or `cl`), automatic `setup.py` / `cibuildwheel` CI & wheel packaging (`py3-none-<plat>`, single-threaded macOS `arm64`, MSVC `cl` on Windows), pure-NumPy/SciPy fallbacks for four core entrypoints (`helmholtz_dehaze_3d[deblur]`, `wiener_iso_3d`, `ct_sieve_u8`, `phase_rand_3d`), the `vesuvius-turbo` OME-Zarr / VC3D `.tifxyz` CLI (`10` subcommands including `report`, `postprocess`, and `preprocess`), `villa_adapter` drop-in wrappers, productized `quality_report` summaries, four runnable `examples/` scripts plus `morse_bridge_live_demo.ipynb`, `CONTRIBUTING.md`, standalone unit/invariance tests, reproducible benchmarks, and four real-data visual validation plates (`assets/`). `v0.4.0` also fixes halo-tiled bridge-cut telemetry so `n_accepted` reports unique cut components while keeping `n_block_cuts_with_halo` separately (output masks remain bit-identical to un-tiled runs). Prebuilt Windows x64 DLLs in `_native/` are optional Intel oneAPI convenience binaries; running `python build_native.py` rebuilds all 10 libraries identically from source with zero MKL/FFTW dependency.

Verified end-to-end (`ALL_10_SUITES_PASS` and `ALL_V040_TESTS_PASS`, including OME-Zarr v3 + VC3D `.tifxyz` + `vesuvius-turbo` CLI + pure-Python fallbacks + `examples/` + notebook cells) on **both** Windows 11 (`icx 2025.2 + oneMKL 2025.2`, and `VCT_FFT=builtin`) **and** Linux (`Ubuntu 24.04 / WSL2, gcc 13.3.0`, zero Intel / MKL / FFTW — linking only `libm`, `libgomp`, `libc`).

## Visual Highlights
- **`assets/fig1_geoseam_real_ct.png`** — On real 116 keV `PHerc. 800` (`33 x 2048 x 2048`, `8.64 um/voxel`), `geoseam_heal_3d` tracks the undulating sheet across dropout bands in `0.99 s` CPU (`561 MB/s` RAM-bandwidth bound at `2048^2`, vs `628–921 MB/s` on `512^2`). Low-intensity dropout (`CT < 52.0`) drops **`9.84%` (raw) → `1.54%` (pure 3D tracking, zero equalization) → `1.05%` (tracking + `cliff_aware_heal`)** (`cliff_frac = 1.08%`).
- **`assets/fig2_morse_bridge.png`** — Evaluates `morse_bridge_cut_3d` on both synthetic 5-sheet benchmarks (`1x1` 16 vox: `Total = 0.5791 -> 0.9985`; `2x2` 64 vox: `Total = 0.5780 -> 0.9950`; `0/0/0` false cuts on clean/punctured/torn controls) **and** genuine `scrollprize/surface_m7_nnunet` (`epoch 4000`, `256^3`, `8.64 um/voxel`) 3D neural masks on `PHerc. 0490A` and `PHerc. 0800` (panels `b, c` show representative mid-volume slices `z=70` and `z=128`; the `7` / `2` unmodified `field=prob` cuts sit on other slices in the `256^3` volumes), alongside exact small-component (`>=64`) baselines and a real-neural-geometry bridge-injection stress test (`PHerc. 0800`: `Betti (212, 203, 3) -> (213, 187, 3)`, `Total = 0.9576 -> 0.9998`, `TopoScore = 0.9722 -> 1.0000`, `VOI_score = 0.9027 -> 0.9993`).
- **`assets/fig3_edgesnap_real_greek.png`** — Controlled PSF-restoration check on public `PHerc. Paris 4` (`9.6 um/voxel`): `ct_edgesnap` restores a `sigma = 4.0 px` blurred thick binary ink mask in `57 ms` CPU (`BF1@0.45, tol = 2 px`: `0.9943 -> 0.9995`, `12.1x` lower boundary error from unrounded values / `11.4x` from 4-decimal rounded values, `Dice = 0.9839 -> 0.9882`, `MAE = 0.0280 -> 0.0171`, `0.00e+00` blank drift).
- **`assets/fig4_helmholtz_dehaze.png`** — Summarizes the 10th native C/OpenMP kernel (`helmholtz_dehaze_3d`): synthetic Paganin phantom Gap-1 CNR & mineral inclusion overshoot (`4.86%` vs Wiener `59.27%`), real paired `PHerc. 0139 pag1000 -> sharp pag0` recovery (`pearson_r = 0.8333 -> 0.9083`), `2x2(+1)` factorial `b1` ablation on `PHerc. 0800_w3`, downstream frozen `surface_m7_nnunet` transfer, and the blind `sigma_z` auto-gate (`0.000000` drift on all 7 sharp/L3/air/noise controls).

## Real Neural-Mask 3D Topology Ablation (`morse_bridge_cut_3d`)
Genuine `scrollprize/surface_m7_nnunet` (`ResidualEncoderUNet`, `3d_fullres`, `epoch 4000`, `264` canonical weights loaded `strict=True`) masks were inferred on public uncompressed level-0 `8.64 um/voxel` `256^3` sub-volumes of `PHerc. 0490A` and `PHerc. 0800` (with neural inference strictly outside `vesuvius-cpu-turbo`, and all `morse_bridge_cut_3d` / homology evaluations 100% CPU-only at `OMP_NUM_THREADS=4`). *No human-labeled 3D GT surface volume is freely downloadable without Kaggle auth; bridge-injection metrics below are explicitly labeled real-neural-geometry stress tests, NOT human GT.*

### Unmodified Real `surface_m7_nnunet` Masks (`256^3`, `8.64 um/voxel`)
| Dataset / Mode | FG % | Betti `(b0, b1, b2)` | `Δb1` | Cut vox (% FG) | Cuts (avg v/c) | `SDice` vs orig |
|---|---:|---|---:|---:|---:|---:|
| `PHerc. 0490A` `m7` (`field=prob`) | `13.725%` | `(707, 722, 20) -> (709, 718, 20)` | `-4` (`-0.55%`) | `74` (`0.003%`) | `7` (`10.57`) | `1.00000` |
| `PHerc. 0490A` `m7` (`field=None`) | `13.725%` | `(707, 722, 20) -> (792, 660, 20)` | `-62` (`-8.59%`) | `3,651` (`0.159%`) | `453` (`8.06`) | `0.99994` |
| `PHerc. 0490A` `small-comp >=64` | `13.725%` | `(707, 722, 20) -> (141, 721, 20)` | `-1` | `5,487` (`0.238%`) | — | — |
| `PHerc. 0800` `m7` (`field=prob`) | `16.678%` | `(213, 187, 3) -> (213, 185, 3)` | `-2` (`-1.07%`) | `16` (`0.001%`) | `2` (`8.00`) | `1.00000` |
| `PHerc. 0800` `m7` (`field=None`) | `16.678%` | `(213, 187, 3) -> (253, 173, 3)` | `-14` (`-7.49%`) | `2,240` (`0.080%`) | `314` (`7.13`) | `0.99996` |
| `PHerc. 0800` `small-comp >=64` | `16.678%` | `(213, 187, 3) -> (55, 187, 3)` | `0` | `1,515` (`0.054%`) | — | — |
| `PHerc. 0490A` `L3` Hessian* (`128^3`) | `11.69%` | `(123, 4681, 101) -> (243, 3892, 98)` | `-789` (`-16.9%`) | `3,334` (`1.360%`) | `661` (`5.04`) | — |

*(\*Non-neural `128^3` `L3` baseline from `v0.2.2`. On `float16`-saved `m7` prob fields, sweeping `bridge_thr` across `0.04 -> 0.02 -> 0.015 -> 0.01` gives identical counts: `79` vox / `8` cuts on `PHerc. 0490A` in `float16` — vs `74` vox / `7` cuts in `float32` above — and `16` vox / `2` cuts on `PHerc. 0800`, showing the geometric homotopy and cap-alignment guards govern selectivity.)*

### Real-Neural-Geometry Bridge-Injection Stress Test (`0.30*Topo + 0.35*SDice@1.5 + 0.35*VOI`, `field=prob`, NOT human GT)
Injected `24` bridges (`16 x 1x1 + 8 x 2x2`, length `2–5` voxels, weak prob `0.65`) into unmodified `surface_m7_nnunet` masks:
- **`PHerc. 0800` (`198` bridge vox):** `Betti (212, 203, 3) -> (213, 187, 3)` (**exact recovery of unmodified ref Betti `(213, 187, 3)`**); `TopoScore: 0.9722 -> 1.0000`, `SDice@1.5: 1.0000 -> 1.0000`, `VOI_score: 0.9027 -> 0.9993` (`VOI_total: 0.2048 -> 0.0013`), **`Total: 0.9576 -> 0.9998`** (`14/24` bridges severed; `32` bridge + `64` sheet vox cut = `0.0034%` FG).
- **`PHerc. 0490A` (fragmented, `b0 = 707`, `170` bridge vox):** `Betti (707, 729, 20) -> (709, 722, 20)`; `TopoScore: 0.9968 -> 0.9991`, `SDice@1.5: 1.0000 -> 1.0000`, `VOI_score: 0.9994 -> 0.9989`, **`Total: 0.9988 -> 0.9993`** (`2/24` severed; `2` bridge + `103` sheet vox cut).

*Why cuts include sheet voxels & how `PHerc. 0800` hits exact ref Betti:* Local Dinic min-cut severs whichever minimal-capacity bottleneck lies inside the cap-guarded 3D ROI — so when adjacent sheet-wall voxels have lower probability than a `0.65`-prob injected bridge, the cut crosses the weaker wall (`32` bridge + `64` sheet vox on `0800`; `2 + 103` on `0490A`). On `PHerc. 0800`, the `24` injected bridges changed topology by `b0: -1, b1: +16` (`(213, 187, 3) -> (212, 203, 3)`); severing `14/24` bridges together with `2` pre-existing local necks restored `(213, 187, 3)` identically.

## 10th Native Kernel: `helmholtz_dehaze_3d` (4-Part Deterministic CPU Ablation)
`helmholtz_dehaze_3d` (`vesuvius_cpu_turbo/csrc/helmholtz_dehaze.c`, zero mandatory Intel/MKL/FFTW) provides two clean modes:
- **`mode="deblur"` (default):** Fast streaming Huber-damped Helmholtz operator (`tan_iters=0`, `284.4 ms` / `1,946.7 MB/s` on `33 x 2048 x 2048`, `DC = 1.000000`).
- **`mode="topo_tangent"`:** Mild Huber-damped Helmholtz + 3D structure-tensor sheet-tangent diffusion (`10` pre / `5` post iterations) gated by squared Westin planarity `c_p^2 = ((lambda_3 - lambda_2) / lambda_3)^2`.
- **Coordinate convention:** `coord="isotropic"` (`alpha_z == alpha_xy`) applies to isotropic 3D volumes; `coord="slab"` (`alpha_z > alpha_xy`) applies strictly to normal-aligned slabs. Setting `log_compress > 0` enables *optional log-domain outlier compression* purely to damp high-attenuation mineral spikes.

### (A) `2x2(+1)` Factorial Ablation — Real `PHerc. 0800_w3` (`33 x 512^2`, `116 keV`, fixed `FG = 30%`, `σ_z = 0.170`, `scale = 0.736`)
| Variant | `b0` | `b1` (vs raw) | `b2` | `gz_std` | `+ Morse b1` (`256^2` crop) | `ms` |
|---|---:|---:|---:|---:|---:|---:|
| `raw` (`FG=30.65%` tie) | `1,543` | `8,960` (base) | `526` | `18.48` | `2,277` (`-38`) | — |
| `wiener_iso` | `2,916` | `31,634` (`+253%`) | `892` | `43.74` | `7,292` (`-622`) | `46.2` |
| `huber_strong` (`1.10, 0.45`, `tan=0`) | `3,040` | `24,330` (`+172%`) | `1,179` | `38.09` | `5,628` (`-350`) | `22.9` |
| `huber_mild` (`0.55, 0.35`, `tan=0`) | `2,797` | `19,987` (`+123%`) | `1,132` | `28.40` | `4,723` (`-247`) | `19.6` |
| `tangent_only_cp` (`6+3`, `c_p^2`) | `785` | `4,715` (`-47.4%`) | `222` | `16.89` | `1,237` (`-25`) | `863.3` |
| `comb_lin_cp` (`0.55, 0.35`, `6+3`, `c_p^2`) | `1,257` | `8,210` (`-8.4%`) | `280` | `24.54` | `2,046` (`-52`) | `903.1` |
| **`comb_lin_cp_10_5` (`topo_tangent`)** | **`1,008`** | **`6,501` (`-27.4%`)** | **`223`** | **`23.18`** | **`1,650` (`-15`)** | `978.6` |
| `comb_log_hetero_cp` (`κ=0.55`) | `2,113` | `9,472` (`+5.7%`) | `177` | `24.55` | `2,265` (`-99`) | `1069.7` |
| `comb_log_hetero_nogate` (`κ=0.55`, no `c_p`) | `1,054` | `5,212` (`-41.8%`) | `120` | `23.79` | `1,322` (`-1`) | `1044.3` |

*Honest gating rigor check (non-Paganin `PHerc. 0490B L3`, `128^3`, forced `blind_scale=False`, `FG = 25%`):* ungated log-tangent reduces `b1: 50,692 -> 13,002` (`3.90x` vs raw, `9.54x` vs Wiener `124,031`), whereas squared-planarity `c_p^2`-gated log-tangent yields `114,276` (`2.25x` worse than raw) and `comb_lin_cp_10_5` yields `63,856` — confirming that **ungated smoothing**, not Helmholtz inversion, drives `L3` `b1` collapse and that `blind_scale=True` is essential on non-Paganin volumes.

### (A2) Real Paired `PHerc. 0139` (`pag1000 -> sharp pag0` reference, `23 x 512^2`)
| Variant | `pearson_r` | `axial_d2_r` | `xy_grad_r` | `DC ratio` |
|---|---:|---:|---:|---:|
| `raw_pag1000` | `0.8333` | `0.8044` | `0.6798` | `1.000000` |
| `wiener_iso` | `0.8907` | `0.8139` | `0.6989` | `1.000000` |
| **`huber_strong` (`mode="deblur"`)** | **`0.9083`** | **`0.8388`** | `0.6982` | `1.000000` |
| `huber_mild` (`0.55, 0.35`, `tan=0`) | `0.8918` | `0.8381` | **`0.7066`** | `1.000000` |
| `comb_lin_cp` (`6+3`) | `0.8575` | `0.7946` | `0.6196` | `1.000000` |
| `comb_lin_cp_10_5` (`10+5`) | `0.8404` | `0.7631` | `0.5720` | `1.000000` |

### (B) Synthetic Paganin Phantom (`64 x 96 x 96`, 1/2/3-vox air gaps, pinholes, mineral inclusion `μ=590` vs sheet `140` / air `40`, `σ_air=4`)
| Variant | `gap1 CNR` | `gap2 CNR` | `gap3 CNR` | `Overshoot %` | `Min peak` | `Betti (b0,b1,b2)` (GT=`5,30,0`) |
|---|---:|---:|---:|---:|---:|---|
| `raw_paganin` | `2.01` | `7.92` | `11.17` | `2.27%` | `535.6` | `(3, 9, 1157)` |
| `wiener_iso` | `2.12` | `3.45` | `3.81` | **`59.27%`** | `916.0` | `(670, 482, 1608)` |
| `huber_mild` (`0.55, 0.35`, `tan=0`) | `1.96` | `3.88` | `4.66` | `8.45%` | `625.2` | `(39, 1100, 1188)` |
| `tangent_only_cp` (`6+3`) | `2.34` | `11.08` | `16.03` | `0.68%` | `534.8` | `(3, 0, 13)` |
| **`comb_lin_cp_10_5` (`topo_tangent`)** | **`2.78`** | `6.09` | `7.55` | **`4.86%`** | `612.2` | `(3, 0, 14)` |
| `comb_log_hetero_cp` (`κ=0.55`*) | `3.12` | `6.28` | `7.49` | `1.80%` | `198.2` | `(5, 87, 8)` |

*(\*Optional log-domain outlier compression trades mineral attenuation fidelity `590 -> 198.2` for stronger spike suppression and sheet separation.)*

- **Pareto framing:** `mode="topo_tangent"` (`comb_lin_cp_10_5`) is a deliberate **contrast-vs-topology Pareto compromise** rather than a strict winner on every single sub-metric: on `PHerc. 0800_w3`, `tangent_only_cp` (`6+3`) achieves lower `b1` (`4,715` vs `6,501`) at softer axial contrast (`gz_std = 16.89` vs `18.48` raw and `23.18` combined); on the synthetic phantom, `comb_lin_cp_10_5` lifts `gap1 CNR` (`2.01 -> 2.78`) while trading slightly lower `gap2/gap3 CNR` (`7.92 -> 6.09`, `11.17 -> 7.55`) and leaving `b0 = 3` (vs `comb_log_hetero_cp` reaching `b0 = 5` at higher `b1 = 87` and compressed mineral peak `590 -> 198.2`).

### (C) Blind `sigma_z` Auto-Gate Identity Table & Throughput (`DC = 1.000000` on every row)
Exact estimator and linear gate ramp in `helmholtz_dehaze.c`:
`sigma_z = 1.4826 * median(|u[z-1] - 2u[z] + u[z+1]| / MAD(u)) / sqrt(6)`,
`applied_scale = clip((0.265 - sigma_z) / 0.129, 0.0, 1.0)` (exact identity when `applied_scale <= 0.02`; e.g., `PHerc. 0800_w3: (0.265 - 0.1701) / 0.129 = 0.736`).
| Volume | Shape | `sigma_z` | `applied_scale` | `max \|diff\|` |
|---|---|---:|---:|---:|
| `PHerc. 0139 pag0` (sharp ref) | `23 x 512 x 512` | `0.3379` | `0.000` | **`0.000000`** |
| `PHerc. 0139 pag50` (mild) | `23 x 512 x 512` | `0.3611` | `0.000` | **`0.000000`** |
| `PHerc. 0490A L3` (`69 um`) | `128^3` | `0.4423` | `0.000` | **`0.000000`** |
| `PHerc. 0490A L3` zero-air | `128^3` | `0.0000` | `0.000` | **`0.000000`** |
| Pure `N(0,1)` noise | `128^3` | `1.0030` | `0.000` | **`0.000000`** |
| Low-noise air (`N(10,2)`) | `128^3` | `1.0073` | `0.000` | **`0.000000`** |
| Unblurred noisy phantom | `64 x 96 x 96` | `1.1336` | `0.000` | **`0.000000`** |
| `PHerc. 0139 pag1000` | `23 x 512 x 512` | `0.1321` | `1.000` | `133.13` |
| `PHerc. 0800_w3` (`116 keV`) | `33 x 512 x 512` | `0.1701` | `0.736` | `83.09` |
| `PHerc. 0490A L0` (`8.64 um`) | `256^3` | `0.1201` | `1.000` | active |
| `PHerc. 0800 L0` (`8.64 um`) | `256^3` | `0.1074` | `1.000` | active |

### (D) Downstream Frozen `surface_m7_nnunet` Transfer (`8.64 um`, `256^3`, `scale = 1.000`, zero retraining)
| Scroll | Input | FG % | Betti `(b0, b1, b2)` | `+ Morse` `(b0, b1, b2)` |
|---|---|---:|---|---|
| `PHerc. 0490A L0` | `raw CT` | `13.725%` | `(707, 722, 20)` | `(709, 718, 20)` |
| `PHerc. 0490A L0` | `deblur` | `14.284%` | `(633, 702, 11)` (`-10.5% b0, -45.0% b2`) | `(633, 695, 11)` |
| `PHerc. 0490A L0` | `topo_tangent` | `14.280%` | **`(607, 601, 17)` (`-14.1% b0, -16.8% b1`)** | `(610, 601, 17)` |
| `PHerc. 0800 L0` | `raw CT` | `16.678%` | **`(213, 187, 3)`** | `(213, 185, 3)` |
| `PHerc. 0800 L0` | `deblur` | `15.929%` | `(245, 216, 4)` | `(245, 212, 4)` |
| `PHerc. 0800 L0` | `topo_tangent` | `15.910%` | `(235, 255, 3)` | `(236, 254, 3)` |

*Takeaway:* Because `surface_m7_nnunet` was trained strictly on raw CT without dehazing augmentation, transfer is scroll-dependent: clear fragmentation gains on `PHerc. 0490A L0`, while `PHerc. 0800 L0` prefers raw CT.

## Additional Real-Scroll Validations (Carried Forward from `v0.2.2`)
- **`geoseam_heal_3d` (`PHerc. 800`, `33 x 2048 x 2048`):** Shared-threshold `CT < 52.0` dropout drops `9.84% -> 1.54%` (tracking-only) `-> 1.05%` (`+ cliff_aware_heal`), `cliff_frac = 1.08%`, `0.99–1.28 s`.
- **`ct_edgesnap` (`PHerc. 0139`, unblurred Argus V3, `6 x 512^2`, `tol = 2 px`):** Neutral vs unguided RL+shock-TV (`AUC 0.8771 -> 0.8773` vs `0.8774`, `AP 0.9066 -> 0.9069` vs `0.9070`, `BF1@0.5 0.1980 -> 0.1977` vs `0.1995`); blank drift `0.000000`, noisy `[0.20, 0.45]` fiber-FP drift `0.003302`.
- **`greek_column_comb` (`thr_joint = 3.134`):** Monotone `z_joint` progression: `0.95` (raw CT fibers, `0/12` FP) → `1.35` (`0.72 cm` `PHerc. 0139`) → `2.13` (`1.87 x 2.06 cm` `PHerc. 0841`) → `3.134` gate.
- **`compute_scatter_relief` (linear ridge probe, `PHerc. 0139 -> 0009B`):** Held-out `0139` AUC `0.4782` (raw mid `0.5353`); cross-scroll `0139 -> 0009B` AUC `0.5550` (invariant to `+z/-z` and `+I/-I`; raw mid `0.5485`).

## Modules & Benchmarks (4 OpenMP Threads, Intel Core i5-13600KF)

| Module | Capability | Windows (`icx + oneMKL`) | Linux (`gcc 13.3.0`, built-in FFT) |
|---|---|---:|---:|
| `sieve` | Fast `uint8` CT screening, artifact gate, conformal recall quantiles | `10,510.0 MB/s` (`3.29 ms` / `33x1024^2`) | `9,477.5 MB/s` (`3.65 ms`) |
| `geoseam_heal` + `fresnel_lock` | 3D geodesic seam healing, chiral surface lock, cubic reslicing | `628.3 MB/s` (`55.07 ms` / `33x512^2`) | `984.1 MB/s` (`35.16 ms`) |
| `metric_pullback` | Jacobian-aware anisotropic EWA `SL(2, R)` & RK2 pullback | `2,310.1 patches/s` (`0.433 ms` / `256^2`) | `2,956.6 patches/s` (`0.338 ms`) |
| `orthnull_edgesnap` | 3D Hermitian phase-randomized chiral null (`PSD err <= 4.62e-07`, blank drift `0.00`) | `118.9 vols/s` (`8.41 ms` / `23x256^2`) | `30.7 vols/s` (`32.61 ms`) |
| `greek_comb` | Rotation-invariant periodic text-line/column detector (Bessel-K1) | `29.9 sheets/s` (`33.45 ms` / `512^2`) | `23.4 sheets/s` (`42.77 ms`) |
| `scatter_relief` | 11-ch Morlet scattering + 3D relief (pol `<= 1.12e-08`, `1000x` gain `<= 1.29e-05`) | `47.5 MB/s` (`507.87 ms` / `23x512^2`) | `50.0 MB/s` (`482.04 ms`) |
| `morse_bridge` | Exact 3D cubical Betti, EDT, VOI, Dinic min-cut | `betti`: `152.8 vols/s` (`6.54 ms`); `cut`: `3.6 vols/s` (`274.57 ms`) | `betti`: `127.0 vols/s` (`7.87 ms`); `cut`: `2.9 vols/s` (`344.30 ms`) |
| `helmholtz_dehaze` | Two-mode Huber-Helmholtz + `c_p^2`-gated tangent + blind `sigma_z` gate | `deblur`: `721.9 MB/s` (`11.62 ms`); `topo`: `21.9 MB/s` (`382.41 ms`) | `deblur`: `1,155.4 MB/s` (`7.26 ms`); `topo`: `41.1 MB/s` (`203.91 ms`) |
| `stream_metric` | Constant-memory byte-seek strip-TIFF Riemannian metric (`g = J^T J`) streamer | `k50 = 1.0000`, `area_cm2 = 6.225` | `k50 = 1.0000`, `area_cm2 = 6.225` |

## Reproducibility
- **Repository:** https://github.com/revrbe-bot/vesuvius-cpu-turbo
- **License:** MIT
- **Hardware & Environment:** Intel Core i5-13600KF (14c/20t), 64 GB RAM, 4 OpenMP threads, zero GPU — tested on Windows 11 (`icx 2025.2 + oneMKL 2025.2` and `VCT_FFT=builtin`) and Linux Ubuntu 24.04 WSL2 (`gcc 13.3.0`, zero MKL/FFTW)
- **Dependencies:** `numpy`, `scipy`, `tifffile`, `pillow` (optional `zarr>=2.16` for OME-Zarr CLI; no GPU, CUDA, PyTorch, model weights, or private data)
- **Verification:** `python build_native.py && python tests/test_smoke_and_invariants.py && python tests/test_v040_features.py` (`ALL_10_SUITES_PASS` + `ALL_V040_TESTS_PASS`) and `python benchmarks/run_benchmarks.py`
