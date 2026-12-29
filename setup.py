"""Setuptools hook compiling native C99/OpenMP kernels during ``pip install .``.

Reuses ``build_native.py`` directly. If no C compiler is available on a user's
machine, installation still succeeds with a clear warning so pure-Python/SciPy
fallbacks remain usable (set ``VCT_REQUIRE_NATIVE=1`` to fail hard instead, e.g.
in CI or wheel builds; set ``VCT_SKIP_NATIVE_BUILD=1`` to skip compilation).
"""
from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py as _build_py
from setuptools.dist import Distribution

try:
    from setuptools.command.bdist_wheel import bdist_wheel as _bdist_wheel
except ImportError:  # pragma: no cover - older setuptools fallback
    _bdist_wheel = None

ROOT = Path(__file__).resolve().parent
_BUILD_ATTEMPTED = False


def _compile_native_kernels() -> bool:
    global _BUILD_ATTEMPTED
    if _BUILD_ATTEMPTED:
        return _has_compiled_native()
    _BUILD_ATTEMPTED = True
    skip = os.environ.get("VCT_SKIP_NATIVE_BUILD", "").strip().lower() in ("1", "true", "yes")
    if skip:
        return _has_compiled_native()
    require = os.environ.get("VCT_REQUIRE_NATIVE", "").strip().lower() in ("1", "true", "yes")
    root_str = str(ROOT)
    added = False
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
        added = True
    try:
        import build_native

        build_native.main()
        return True
    except Exception as exc:
        if require:
            raise
        warnings.warn(
            f"vesuvius-cpu-turbo native C99/OpenMP build skipped ({exc}). "
            "Installing with pure-Python/SciPy fallbacks for helmholtz_dehaze_3d[deblur], "
            "wiener_iso_3d, ct_sieve_u8, and phase_rand_3d. Install a C compiler "
            "(gcc/clang/icx/cl) and run 'python build_native.py' for full native speed.",
            RuntimeWarning,
            stacklevel=2,
        )
        return False
    finally:
        if added and root_str in sys.path:
            sys.path.remove(root_str)


def _has_compiled_native() -> bool:
    native_dir = ROOT / "vesuvius_cpu_turbo" / "_native"
    sfx = ".dll" if os.name == "nt" else ".so"
    return native_dir.is_dir() and any(native_dir.glob(f"*{sfx}"))


class BuildPyWithNative(_build_py):
    """Compile native kernels before copying package data into build_lib."""

    def run(self) -> None:
        if not self.dry_run:
            _compile_native_kernels()
        super().run()


class BinaryDistribution(Distribution):
    """Mark distributions with compiled native libs as platform-specific."""

    def has_ext_modules(self) -> bool:
        return _has_compiled_native()


cmdclass: dict = {"build_py": BuildPyWithNative}
if _bdist_wheel is not None:

    class BDistWheelPlatform(_bdist_wheel):
        def finalize_options(self) -> None:
            _compile_native_kernels()
            super().finalize_options()
            if _has_compiled_native():
                self.root_is_pure = False

        def get_tag(self) -> tuple[str, str, str]:
            py_tag, abi_tag, plat_tag = super().get_tag()
            if _has_compiled_native():
                # Native libraries are loaded via ctypes (zero libpython ABI dependency).
                return ("py3", "none", plat_tag)
            return (py_tag, abi_tag, plat_tag)

    cmdclass["bdist_wheel"] = BDistWheelPlatform

setup(
    cmdclass=cmdclass,
    distclass=BinaryDistribution,
)
