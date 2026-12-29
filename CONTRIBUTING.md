# Contributing to `vesuvius-cpu-turbo`

Thank you for your interest in improving pure-CPU tooling for Herculaneum scroll geometry, topology cleanup, and physics-based preprocessing.

## Design Principles
- **100% CPU-only:** Every library function, test, example, and benchmark must run with `CUDA_VISIBLE_DEVICES=-1` and zero PyTorch/CUDA dependencies.
- **Zero mandatory vendor stack:** Native kernels compile cleanly with `VCT_FFT=builtin` (built-in C99 Cooley-Tukey / Bluestein FFT in `vesuvius_cpu_turbo/csrc/vct_fft.h`) on Linux, macOS, and Windows.
- **No private data or model weights:** Never commit scroll volumes, competition evaluation labels, neural network weights, or credentials.

## Local Development Setup

Set CPU-only thread controls in your shell:

- **Linux / macOS (`bash` / `zsh`):**
  ```bash
  export CUDA_VISIBLE_DEVICES=-1
  export OMP_NUM_THREADS=4
  export MKL_NUM_THREADS=4
  python3 -m venv .venv
  source .venv/bin/activate
  pip install -e ".[zarr,dev]" --no-build-isolation
  VCT_FFT=builtin python build_native.py
  ```
- **Windows (`PowerShell`):**
  ```powershell
  $env:CUDA_VISIBLE_DEVICES = "-1"
  $env:OMP_NUM_THREADS = "4"
  $env:MKL_NUM_THREADS = "4"
  python -m venv .venv
  .\.venv\Scripts\Activate.ps1
  pip install -e ".[zarr,dev]" --no-build-isolation
  $env:VCT_FFT = "builtin"
  python build_native.py
  ```

### Platform Build Notes
- **Linux:** `gcc` (with `libgomp`) is detected automatically. Use `VCT_ARCH=-mtune=generic` when building distributable wheels instead of `-march=native`.
- **macOS (`arm64`):** Prebuilt wheels build single-threaded intentionally (no bundled `libomp.dylib`). For multi-threaded local builds, run `brew install libomp && python build_native.py` (Apple Clang requires `-Xpreprocessor -fopenmp` plus `libomp` include/lib paths; `build_native.py` falls back cleanly to single-threaded mode if `-fopenmp` is unsupported).
- **Windows:** `build_native.py` searches `CC` -> Intel `icx` -> `gcc` -> `clang` -> MSVC `cl`. With `pip install .`, `setup.py` invokes `build_native.py` automatically and warns (instead of aborting) if no C compiler is installed. Set `VCT_REQUIRE_NATIVE=1` in CI to fail hard if compilation fails, or `VCT_SKIP_NATIVE_BUILD=1` to skip compilation explicitly.

## Verification & Benchmarks

Before opening a pull request, run:

```bash
vesuvius-turbo info
python tests/test_smoke_and_invariants.py
python tests/test_v040_features.py
python examples/01_cut_bridges_quickstart.py
python examples/02_helmholtz_dehaze_quickstart.py
python examples/03_heal_tifxyz_zarr_pipeline.py
python examples/04_reproduce_public_benchmarks.py
python benchmarks/run_benchmarks.py
```

If you modify `vesuvius_cpu_turbo/csrc/`, verify compilation under `VCT_FFT=builtin` with zero new warnings (`-Wall -Wextra -Wno-unused-parameter`) and avoid changing existing C ABI signatures without updating both Python wrappers and tests.

## Good First Issues

1. **Add remaining pure-NumPy/SciPy fallbacks (`geoseam_heal_3d`, `ewa_pullback_2d`, `greek_column_comb`):** Follow the one-time `warn_native_fallback(...)` pattern in `helmholtz_dehaze.py`, `sieve.py`, and `orthnull_edgesnap.py`, with parity tests mocking `load_native_lib`.
2. **Windows ARM64 CI & wheel smoke check:** Extend `.github/workflows/ci.yml` and `.github/workflows/wheels.yml` to verify compilation and `tests/test_smoke_and_invariants.py` on Windows ARM64 runners.
3. **Upstream `villa` pre/post-processing PR:** Wire `vesuvius_cpu_turbo.villa_adapter` (`postprocess_villa_surface`, `preprocess_villa_slab`, `survey_villa_segment`) into an optional CLI hook in `villa` with zero extra GPU dependencies.
4. **Zarr v3 sharding & non-contiguous chunk edge-case tests:** Add tests covering Zarr v3 sharded stores, odd volume shapes not divisible by `block_size`, and small-halo boundary cuts in `cut_bridges_volume`.
5. **Public scroll reproducibility script:** Expand `examples/04_reproduce_public_benchmarks.py` (or add a companion manifest) with pinned public URLs, SHA-256 checksums, and optional download verification for reproducing published `PHerc. 0800` / `PHerc. 0490A` / `PHerc. 0139` numbers.
6. **Additional interactive notebooks:** Add focused notebooks alongside `examples/morse_bridge_live_demo.ipynb` demonstrating (a) `helmholtz_dehaze_3d` blind `sigma_z` gating + mineral overshoot vs Wiener and (b) `.tifxyz` geodesic seam healing with `survey_villa_segment`.
