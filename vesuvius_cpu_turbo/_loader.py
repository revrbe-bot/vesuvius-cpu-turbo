"""Cross-platform native library loader for AVX2/oneMKL kernels."""
from __future__ import annotations

import ctypes
import glob
import os
from pathlib import Path

_DLL_SUFFIX = ".dll" if os.name == "nt" else ".so"


def native_lib_path(here: Path, stem: str) -> Path:
    return here / "_native" / f"{stem}{_DLL_SUFFIX}"


def load_native_lib(lib_path: Path, uses_mkl: bool = False) -> ctypes.CDLL:
    if not lib_path.exists():
        raise FileNotFoundError(f"Missing {lib_path}; run 'python build_native.py' to compile native kernels.")
    if os.name == "nt":
        patterns = [r"C:\Program Files (x86)\Intel\oneAPI\compiler\*\bin"]
        if uses_mkl:
            patterns.append(r"C:\Program Files (x86)\Intel\oneAPI\mkl\*\bin")
        extra_dirs: list[str] = []
        for pattern in patterns:
            for directory in sorted(glob.glob(pattern)):
                if os.path.isdir(directory):
                    extra_dirs.append(directory)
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
