"""Cross-platform native builder for `vesuvius-cpu-turbo`.

Compiles all 10 C/OpenMP kernels from `vesuvius_cpu_turbo/csrc/` into
`vesuvius_cpu_turbo/_native/` with zero mandatory Intel or MKL dependency.

Compiler auto-detection:
  - Windows: `CC` env -> Intel oneAPI `icx.exe` -> `gcc` -> `clang` -> MSVC `cl`
  - Linux/macOS: `CC` env -> `gcc` -> `clang` -> `icx`

FFT backend auto-detection (override with `VCT_FFT=mkl|fftw|builtin`):
  1. Intel oneMKL DFTI (`-DVCT_USE_MKL`) if installed
  2. FFTW3 single-precision (`-DVCT_USE_FFTW -lfftw3f`) if installed (POSIX)
  3. Built-in zero-dependency C99 + OpenMP Cooley-Tukey / Bluestein FFT (`vct_fft.h`)

Usage:
    python build_native.py
    VCT_FFT=builtin python build_native.py
"""
from __future__ import annotations

import glob
import os
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CSRC = ROOT / "vesuvius_cpu_turbo" / "csrc"
OUT = ROOT / "vesuvius_cpu_turbo" / "_native"
OUT.mkdir(parents=True, exist_ok=True)

KERNELS = [
    ("tifxyz_metric", "libtifxyz_metric", False),
    ("fresnel_lock", "libfresnel_lock", False),
    ("geoseam_heal", "libgeoseam_heal", False),
    ("metric_pullback", "libmetric_pullback", False),
    ("orthnull_edgesnap", "liborthnull_edgesnap", True),
    ("greek_comb", "libgreek_comb", True),
    ("scatter_relief", "libscatter_relief", True),
    ("ct_sieve", "libct_sieve", False),
    ("morse_bridge", "libmorse_bridge", False),
    ("helmholtz_dehaze", "libhelmholtz_dehaze", True),
]


def _find_icx_win() -> str | None:
    hits = sorted(glob.glob(r"C:\Program Files (x86)\Intel\oneAPI\compiler\*\bin\icx.exe"))
    return hits[-1] if hits else shutil.which("icx")


def _find_mkl_win() -> tuple[str | None, str | None]:
    mkl_incs = sorted(glob.glob(r"C:\Program Files (x86)\Intel\oneAPI\mkl\*\include"))
    mkl_libs = sorted(glob.glob(r"C:\Program Files (x86)\Intel\oneAPI\mkl\*\lib"))
    inc = mkl_incs[-1] if mkl_incs else None
    lib = mkl_libs[-1] if mkl_libs else None
    if inc and lib and Path(inc, "mkl_dfti.h").is_file() and Path(lib, "mkl_rt.lib").is_file():
        return inc, lib
    return None, None


def _find_mkl_posix() -> tuple[str | None, str | None]:
    roots = []
    if os.environ.get("MKLROOT"):
        roots.append(os.environ["MKLROOT"])
    roots.append("/opt/intel/oneapi/mkl/latest")
    roots.extend(sorted(glob.glob("/opt/intel/oneapi/mkl/*"), reverse=True))
    for r in roots:
        inc = Path(r) / "include"
        if not (inc / "mkl_dfti.h").is_file():
            continue
        for lib_rel in ("lib/intel64", "lib"):
            lib = Path(r) / lib_rel
            if (lib / "libmkl_rt.so").is_file() or (lib / "libmkl_rt.dylib").is_file():
                return str(inc), str(lib)
    return None, None


def _probe_compile(cc: str, code: str, flags: list[str], extra_libs: list[str] | None = None) -> bool:
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "probe.c"
        out = Path(td) / "probe.bin"
        src.write_text(code, encoding="utf-8")
        cmd = [cc, *flags, str(src), *(extra_libs or []), "-o", str(out)]
        res = subprocess.run(cmd, capture_output=True, text=True)
        return res.returncode == 0


def _requested_fft() -> str:
    val = os.environ.get("VCT_FFT", "auto").strip().lower()
    if val not in ("auto", "mkl", "fftw", "builtin"):
        raise ValueError(f"Unsupported VCT_FFT={val!r}; expected auto, mkl, fftw, or builtin.")
    return val


def _select_arch_flag() -> list[str]:
    if "VCT_ARCH" in os.environ:
        val = os.environ["VCT_ARCH"].strip()
        return val.split() if val else []
    mach = platform.machine().lower()
    if mach in ("x86_64", "amd64", "x64"):
        return ["-march=native"]
    return []


def _cleanup_intermediates(out_stem: str, src_stem: str) -> None:
    for ext in (".exp", ".lib", ".obj"):
        tmp = OUT / f"{out_stem}{ext}"
        if tmp.exists():
            tmp.unlink()
        tmp_cwd = ROOT / f"{src_stem}{ext}"
        if tmp_cwd.exists():
            tmp_cwd.unlink()


def build_win() -> None:
    cc_env = os.environ.get("CC", "").strip()
    if cc_env:
        cc = shutil.which(cc_env) or cc_env
    else:
        cc = _find_icx_win() or shutil.which("gcc") or shutil.which("clang") or shutil.which("cl")
    if not cc:
        raise RuntimeError("No C compiler found on Windows (icx, gcc, clang, or cl).")

    cc_name = Path(cc).stem.lower()
    is_icx = cc_name in ("icx", "icx-cl")
    is_cl = cc_name == "cl"
    is_gnu = not (is_icx or is_cl)

    req = _requested_fft()
    mkl_inc, mkl_lib = _find_mkl_win()
    if req == "mkl":
        if not (mkl_inc and mkl_lib and (is_icx or is_cl)):
            raise RuntimeError("VCT_FFT=mkl requested, but Intel oneMKL (or icx/cl) was not found.")
        fft_backend = "mkl"
    elif req == "fftw":
        raise RuntimeError("VCT_FFT=fftw auto-build is POSIX-only; use VCT_FFT=builtin or mkl on Windows.")
    elif req == "builtin":
        fft_backend = "builtin"
    else:
        fft_backend = "mkl" if (mkl_inc and mkl_lib and (is_icx or is_cl)) else "builtin"

    print(f"Compiler: {cc} | FFT backend: {fft_backend}", flush=True)
    for src_stem, out_stem, uses_fft in KERNELS:
        cfile = CSRC / f"{src_stem}.c"
        out_dll = OUT / f"{out_stem}.dll"
        if is_icx:
            cmd = [
                cc, "/O3", "/Qopenmp", "/QxAVX2", "/fp:fast", "/LD",
                "/W3", "/nologo", f"/I{CSRC}", str(cfile), f"/Fe:{out_dll}",
            ]
            if uses_fft and fft_backend == "mkl":
                cmd.extend(["/DVCT_USE_MKL", f"/I{mkl_inc}", "/link", f"/LIBPATH:{mkl_lib}", "mkl_rt.lib"])
        elif is_cl:
            cmd = [
                cc, "/O2", "/openmp", "/LD", "/W3", "/nologo",
                f"/I{CSRC}", str(cfile), f"/Fe:{out_dll}",
            ]
            if uses_fft and fft_backend == "mkl":
                cmd.extend(["/DVCT_USE_MKL", f"/I{mkl_inc}", "/link", f"/LIBPATH:{mkl_lib}", "mkl_rt.lib"])
        else:
            arch_flags = _select_arch_flag()
            cmd = [
                cc, "-O3", *arch_flags, "-fopenmp", "-shared", "-fPIC",
                "-Wall", "-Wextra", "-Wno-unused-parameter",
                f"-I{CSRC}", str(cfile), "-lm", "-o", str(out_dll),
            ]
        print(f"Building {src_stem}.c -> {out_dll.name}", flush=True)
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.stdout.strip():
            print(res.stdout.strip(), flush=True)
        if res.stderr.strip():
            print(res.stderr.strip(), flush=True)
        if res.returncode != 0:
            raise RuntimeError(f"Build failed for {src_stem}.c (rc={res.returncode})")
        if not is_gnu:
            _cleanup_intermediates(out_stem, src_stem)
        print(f"  OK ({out_dll.stat().st_size:,} bytes)", flush=True)


def build_posix() -> None:
    cc_env = os.environ.get("CC", "").strip()
    cc = (shutil.which(cc_env) or cc_env) if cc_env else (shutil.which("gcc") or shutil.which("clang") or shutil.which("icx"))
    if not cc:
        raise RuntimeError("No C compiler found (gcc, clang, or icx).")

    arch_flags = _select_arch_flag()
    omp_flags = ["-fopenmp"] if _probe_compile(cc, "#include <omp.h>\nint main(void){return omp_get_max_threads()>0?0:1;}\n", ["-fopenmp"]) else []
    if not omp_flags:
        print("Warning: OpenMP (-fopenmp) not supported by compiler; building single-threaded.", flush=True)

    req = _requested_fft()
    mkl_inc, mkl_lib = _find_mkl_posix()
    has_fftw = _probe_compile(cc, "#include <fftw3.h>\nint main(void){fftwf_cleanup();return 0;}\n", [], ["-lfftw3f", "-lm"])

    if req == "mkl":
        if not (mkl_inc and mkl_lib):
            raise RuntimeError("VCT_FFT=mkl requested, but Intel oneMKL headers/libraries were not found.")
        fft_backend = "mkl"
    elif req == "fftw":
        if not has_fftw:
            raise RuntimeError("VCT_FFT=fftw requested, but fftw3f headers/library were not found.")
        fft_backend = "fftw"
    elif req == "builtin":
        fft_backend = "builtin"
    else:
        if mkl_inc and mkl_lib:
            fft_backend = "mkl"
        elif has_fftw:
            fft_backend = "fftw"
        else:
            fft_backend = "builtin"

    print(f"Compiler: {cc} | Arch: {' '.join(arch_flags) or 'default'} | OpenMP: {'on' if omp_flags else 'off'} | FFT backend: {fft_backend}", flush=True)
    for src_stem, out_stem, uses_fft in KERNELS:
        cfile = CSRC / f"{src_stem}.c"
        out_so = OUT / f"{out_stem}.so"
        cmd = [
            cc, "-O3", *arch_flags, *omp_flags, "-shared", "-fPIC",
            "-Wall", "-Wextra", "-Wno-unused-parameter",
            f"-I{CSRC}", str(cfile),
        ]
        if uses_fft:
            if fft_backend == "mkl":
                cmd.extend(["-DVCT_USE_MKL", f"-I{mkl_inc}", f"-L{mkl_lib}", "-lmkl_rt", f"-Wl,-rpath,{mkl_lib}"])
            elif fft_backend == "fftw":
                cmd.extend(["-DVCT_USE_FFTW", "-lfftw3f"])
        cmd.extend(["-lm", "-o", str(out_so)])
        print(f"Building {src_stem}.c -> {out_so.name}", flush=True)
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.stdout.strip():
            print(res.stdout.strip(), flush=True)
        if res.stderr.strip():
            print(res.stderr.strip(), flush=True)
        if res.returncode != 0:
            raise RuntimeError(f"Build failed for {src_stem}.c (rc={res.returncode})")
        print(f"  OK ({out_so.stat().st_size:,} bytes)", flush=True)


def main() -> None:
    if os.name == "nt":
        build_win()
    else:
        build_posix()
    print(f"BUILT_ALL {len(KERNELS)} native libraries -> {OUT}")


if __name__ == "__main__":
    main()
