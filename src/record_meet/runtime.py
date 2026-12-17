"""CUDA/cuBLAS/cuDNN shared library bootstrap for Linux virtual environments."""

from __future__ import annotations

import ctypes
import importlib.util
import os
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

NVIDIA_PACKAGES: tuple[str, ...] = ("nvidia.cublas", "nvidia.cudnn")

# Order matters so dependent libraries (e.g. libcublas, libcudnn_cnn) resolve symbols cleanly.
PRIORITY_SHARED_LIBS: tuple[str, ...] = (
    "libcublasLt.so.12",
    "libcublas.so.12",
    "libcudnn.so.9",
    "libcudnn_ops.so.9",
    "libcudnn_cnn.so.9",
)

REQUIRED_CUDA_LIBS: tuple[str, ...] = (
    "libcublas.so.12",
    "libcudnn.so.9",
    "libcudnn_ops.so.9",
    "libcudnn_cnn.so.9",
)


@dataclass(frozen=True)
class CudaBootstrapResult:
    """Result of discovering and preloading NVIDIA CUDA libraries from the Python environment."""

    lib_dirs: tuple[Path, ...] = ()
    preloaded: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()


def discover_nvidia_lib_dirs(
    packages: Sequence[str] = NVIDIA_PACKAGES,
) -> list[Path]:
    """Locate nvidia/*/lib directories inside the active Python environment."""
    dirs: list[Path] = []
    seen: set[Path] = set()
    for pkg in packages:
        try:
            spec = importlib.util.find_spec(pkg)
        except (ModuleNotFoundError, ValueError):
            continue
        if spec is None or not spec.submodule_search_locations:
            continue
        for location in spec.submodule_search_locations:
            lib_dir = Path(location) / "lib"
            if lib_dir.is_dir():
                resolved = lib_dir.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    dirs.append(resolved)
    return dirs


def _prepend_ld_library_path(lib_dirs: Sequence[Path]) -> None:
    if not lib_dirs:
        return
    current = [entry for entry in os.environ.get("LD_LIBRARY_PATH", "").split(":") if entry]
    additions = [str(d) for d in lib_dirs if str(d) not in current]
    if additions:
        os.environ["LD_LIBRARY_PATH"] = ":".join([*additions, *current])


def _ordered_shared_libs(lib_dirs: Sequence[Path]) -> list[Path]:
    discovered: dict[str, Path] = {}
    for lib_dir in lib_dirs:
        if not lib_dir.is_dir():
            continue
        for path in sorted(lib_dir.glob("*.so*")):
            if path.is_file() and path.name not in discovered:
                discovered[path.name] = path

    ordered: list[Path] = []
    for name in PRIORITY_SHARED_LIBS:
        if name in discovered:
            ordered.append(discovered.pop(name))
    ordered.extend(discovered.values())
    return ordered


def _load_global(path: str) -> Any:
    return ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)


def bootstrap_cuda_libraries(
    *,
    lib_dirs: Sequence[Path] | None = None,
    loader: Callable[[str], Any] | None = None,
) -> CudaBootstrapResult:
    """Preload cuBLAS/cuDNN libraries from the venv so ctranslate2 can dlopen them on Linux."""
    if lib_dirs is None:
        if sys.platform != "linux":
            return CudaBootstrapResult()
        resolved_dirs = discover_nvidia_lib_dirs()
    else:
        resolved_dirs = list(lib_dirs)

    if not resolved_dirs:
        return CudaBootstrapResult()

    _prepend_ld_library_path(resolved_dirs)

    cdll_loader = loader or _load_global
    preloaded: list[str] = []
    errors: list[str] = []
    for so_path in _ordered_shared_libs(resolved_dirs):
        try:
            cdll_loader(str(so_path))
            preloaded.append(so_path.name)
        except OSError as exc:
            errors.append(f"{so_path.name}: {exc}")

    return CudaBootstrapResult(
        lib_dirs=tuple(resolved_dirs),
        preloaded=tuple(preloaded),
        errors=tuple(errors),
    )


def verify_cuda_libraries(
    required_libs: Sequence[str] = REQUIRED_CUDA_LIBS,
    *,
    loader: Callable[[str], Any] | None = None,
) -> list[str]:
    """Verify required CUDA shared libraries resolve by bare soname for ctranslate2 dlopen."""
    cdll_loader = loader or ctypes.CDLL
    failures: list[str] = []
    for lib_name in required_libs:
        try:
            cdll_loader(lib_name)
        except OSError as exc:
            failures.append(f"{lib_name}: {exc}")
    return failures
