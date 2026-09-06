"""Native-library identity correction for the frozen E1-v2 v15 evaluator."""

from __future__ import annotations

import os
import stat
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType

from ad_diag import e1_v2_validation_v15_runtime as v15
from ad_diag.util import sha

REQUIRED_LIGHTGBM_PACKAGE_SHA256 = (
    "ebdcaed150dcbec52107d6c0e696031dfd5120c7231d05c9ad5fdf7ce21ff94e"
)
REQUIRED_LIGHTGBM_LIBPATH_SHA256 = (
    "5a330bae64674386a611349a7bb7e505914d05227f63c500c08b1bfb086857cb"
)


def _path_without_symlink_components(path: Path) -> Path:
    """Resolve an absolute extant path after rejecting every symlink component."""
    if not path.is_absolute():
        raise RuntimeError("LightGBM identity path must be absolute")
    current = Path(path.anchor)
    for part in path.parts[1:]:
        current = current / part
        metadata = current.lstat()
        if stat.S_ISLNK(metadata.st_mode):
            raise RuntimeError("LightGBM identity path contains a symlink")
    return path.resolve(strict=True)


def _regular_file_in_prefix(path: Path, expected_prefix: Path, label: str) -> Path:
    resolved_prefix = _path_without_symlink_components(expected_prefix)
    resolved = _path_without_symlink_components(path)
    metadata = resolved.lstat()
    if not stat.S_ISREG(metadata.st_mode):
        raise RuntimeError(f"{label} is not a regular file")
    if resolved_prefix not in resolved.parents:
        raise RuntimeError(f"{label} is outside the pinned virtual environment")
    return resolved


def _loaded_name(libpath_module: ModuleType | object) -> Path:
    loaded = getattr(libpath_module, "_LIB", None)
    name = getattr(loaded, "_name", None)
    if not isinstance(name, (str, bytes, os.PathLike)):
        raise TypeError("LightGBM loaded CDLL identity is missing or invalid")
    return Path(os.fsdecode(os.fspath(name)))


def _discovered_paths(libpath_module: ModuleType | object) -> tuple[Path, ...]:
    finder = getattr(libpath_module, "_find_lib_path", None)
    if not callable(finder):
        raise TypeError("LightGBM native-library discovery function is unavailable")
    discovered = finder()
    if not isinstance(discovered, Sequence) or isinstance(discovered, (str, bytes)):
        raise TypeError("LightGBM native-library discovery result is invalid")
    paths = tuple(Path(os.fsdecode(os.fspath(value))) for value in discovered)
    if len(paths) != 1:
        raise RuntimeError("LightGBM native-library discovery is ambiguous")
    return paths


def resolve_loaded_library(libpath_module: ModuleType | object, expected_prefix: Path) -> Path:
    """Return the unique loaded library only when CDLL and discovery agree exactly."""
    loaded = _regular_file_in_prefix(
        _loaded_name(libpath_module), expected_prefix, "loaded LightGBM library"
    )
    discovered = _regular_file_in_prefix(
        _discovered_paths(libpath_module)[0], expected_prefix, "discovered LightGBM library"
    )
    if loaded != discovered:
        raise RuntimeError("loaded and discovered LightGBM libraries do not agree")
    return loaded


def inspect_lightgbm_identity(
    lightgbm_module: ModuleType | object,
    libpath_module: ModuleType | object,
    expected_prefix: Path,
    *,
    required_version: str = v15.REQUIRED_LIGHTGBM_VERSION,
    required_library_sha256: str = v15.REQUIRED_LIGHTGBM_LIBRARY_SHA256,
    required_package_sha256: str = REQUIRED_LIGHTGBM_PACKAGE_SHA256,
    required_libpath_sha256: str = REQUIRED_LIGHTGBM_LIBPATH_SHA256,
) -> dict[str, object]:
    module_name = getattr(lightgbm_module, "__file__", None)
    libpath_name = getattr(libpath_module, "__file__", None)
    if not isinstance(module_name, (str, bytes, os.PathLike)) or not isinstance(
        libpath_name, (str, bytes, os.PathLike)
    ):
        raise TypeError("LightGBM package identity is missing")
    module = _regular_file_in_prefix(
        Path(os.fsdecode(os.fspath(module_name))), expected_prefix, "LightGBM package"
    )
    libpath = _regular_file_in_prefix(
        Path(os.fsdecode(os.fspath(libpath_name))), expected_prefix, "LightGBM libpath module"
    )
    if module.parent != libpath.parent:
        raise RuntimeError("LightGBM package and libpath module locations disagree")
    version = str(getattr(lightgbm_module, "__version__", ""))
    library = resolve_loaded_library(libpath_module, expected_prefix)
    identity: dict[str, object] = {
        "lightgbm_version": version,
        "lightgbm_module": str(module),
        "lightgbm_module_sha256": sha(module),
        "lightgbm_libpath_module": str(libpath),
        "lightgbm_libpath_sha256": sha(libpath),
        "lightgbm_library": str(library),
        "lightgbm_library_sha256": sha(library),
        "loaded_library_matches_discovery": True,
    }
    required = {
        "lightgbm_version": required_version,
        "lightgbm_module_sha256": required_package_sha256,
        "lightgbm_libpath_sha256": required_libpath_sha256,
        "lightgbm_library_sha256": required_library_sha256,
        "loaded_library_matches_discovery": True,
    }
    if {key: identity[key] for key in required} != required:
        raise RuntimeError("pinned LightGBM package or native-library identity mismatch")
    return identity


def inspect_backend(repository: Path) -> dict[str, object]:
    """Verify the frozen CUDA-trained environment without claiming CUDA prediction."""
    import lightgbm
    import torch
    from lightgbm import libpath

    expected_prefix = repository / ".venv"
    identity = inspect_lightgbm_identity(lightgbm, libpath, expected_prefix)
    nccl_value = torch.cuda.nccl.version()
    nccl = (
        ".".join(str(item) for item in nccl_value)
        if isinstance(nccl_value, tuple)
        else str(nccl_value)
    )
    identity.update(
        {
            "gpu_available": bool(torch.cuda.is_available()),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "",
            "cuda_runtime": str(torch.version.cuda),
            "nccl": nccl,
            "trained_device_type": "cuda",
            "trained_gpu_device_id": 0,
            "trained_num_gpu": 1,
            "prediction_backend": "cpu_native_tree_traversal",
        }
    )
    required = {
        "gpu_available": True,
        "gpu_name": v15.REQUIRED_GPU,
        "cuda_runtime": v15.REQUIRED_CUDA,
        "nccl": v15.REQUIRED_NCCL,
        "trained_device_type": "cuda",
        "trained_gpu_device_id": 0,
        "trained_num_gpu": 1,
        "prediction_backend": "cpu_native_tree_traversal",
    }
    if {key: identity[key] for key in required} != required:
        raise RuntimeError("CUDA-trained artifact or runtime identity mismatch")
    return identity
