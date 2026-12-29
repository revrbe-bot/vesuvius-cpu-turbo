"""Cross-platform native library loader for AVX2/oneMKL kernels."""
from __future__ import annotations

import ctypes
import glob
import os
import shutil
import warnings
from pathlib import Path

_DLL_SUFFIX = ".dll" if os.name == "nt" else ".so"
_WARNED_FALLBACKS: set[str] = set()


def native_lib_path(here: Path, stem: str) -> Path:
    return here / "_native" / f"{stem}{_DLL_SUFFIX}"


def warn_native_fallback(func_name: str, exc: Exception) -> None:
    """Emit a clear one-time warning when falling back to pure-NumPy/SciPy."""
    if func_name in _WARNED_FALLBACKS:
        return
    _WARNED_FALLBACKS.add(func_name)
    warnings.warn(
        f"Native C99/OpenMP kernel unavailable for '{func_name}' ({exc}). "
        "Running pure-NumPy/SciPy fallback (slower than native C99/OpenMP). "
        "Run 'python build_native.py' with gcc/clang/icx/cl for full speed.",
        RuntimeWarning,
        stacklevel=3,
    )


def reset_fallback_warnings() -> None:
    """Reset one-time fallback warning state (useful for unit tests)."""
    _WARNED_FALLBACKS.clear()


def load_native_lib(lib_path: Path, uses_mkl: bool = False) -> ctypes.CDLL:
    if not lib_path.exists():
        raise FileNotFoundError(f"Missing {lib_path}; run 'python build_native.py' to compile native kernels.")
    if os.name == "nt":
        extra_dirs: list[str] = [str(lib_path.parent)]
        patterns = [
            r"C:\Program Files (x86)\Intel\oneAPI\compiler\*\bin",
            r"C:\msys64\ucrt64\bin",
            r"C:\msys64\mingw64\bin",
        ]
        if uses_mkl:
            patterns.append(r"C:\Program Files (x86)\Intel\oneAPI\mkl\*\bin")
        for tool in (os.environ.get("CC", "").strip(), "gcc", "clang"):
            if not tool:
                continue
            resolved = shutil.which(tool) or (tool if os.path.isfile(tool) else None)
            if resolved:
                tdir = os.path.dirname(os.path.abspath(resolved))
                if os.path.isdir(tdir) and tdir not in extra_dirs:
                    extra_dirs.append(tdir)
        for pattern in patterns:
            for directory in sorted(glob.glob(pattern)):
                if os.path.isdir(directory) and directory not in extra_dirs:
                    extra_dirs.append(directory)
        for directory in extra_dirs:
            if hasattr(os, "add_dll_directory"):
                try:
                    os.add_dll_directory(directory)
                except OSError:
                    pass
        if extra_dirs:
            cur = os.environ.get("PATH", "")
            missing = [d for d in extra_dirs if d.lower() not in cur.lower()]
            if missing:
                os.environ["PATH"] = os.pathsep.join(missing) + os.pathsep + cur
        if uses_mkl:
            for directory in extra_dirs:
                rt = os.path.join(directory, "mkl_rt.2.dll")
                if os.path.isfile(rt):
                    try:
                        ctypes.CDLL(rt)
                        break
                    except OSError:
                        pass
    return ctypes.CDLL(str(lib_path))
