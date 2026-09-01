import numpy as np
import pytest

from ad_diag.detectors import cusum_flags, ewma_flags, interval_violation, pelt_flags
from ad_diag.pipeline import (
    REQUIRED_NVIDIA_GPU,
    _gpu_params,
    _validate_cuda_configuration,
    _validate_nvidia_smi_output,
)


def test_detector_variants_have_distinct_definitions() -> None:
    scores = np.array([0.0, 0.1, 0.2, 1.8, 1.9, 2.0, 0.1, 0.0])
    assert interval_violation(np.array([0.0]), np.array([1.0])).tolist() == [True]
    assert cusum_flags(scores).dtype == bool
    assert ewma_flags(scores).dtype == bool
    assert pelt_flags(scores, penalty=0.1).dtype == bool
    assert cusum_flags(scores).shape == ewma_flags(scores).shape == pelt_flags(scores).shape


def test_core_lightgbm_params_cannot_fallback_to_cpu() -> None:
    parameters = _gpu_params()
    assert parameters["device_type"] == "cuda"
    assert parameters["gpu_device_id"] == 0
    assert parameters["num_gpu"] == 1
    assert parameters["num_threads"] == 4
    assert parameters["max_bin"] == 63
    assert parameters["seed"] == 20260831


@pytest.mark.parametrize(
    "parameters",
    [
        {"device_type": "gpu", "gpu_device_id": 0, "num_gpu": 1, "num_threads": 4},
        {"device_type": "cpu", "gpu_device_id": 0, "num_gpu": 1, "num_threads": 4},
        {"device_type": "cuda", "gpu_device_id": -1, "num_gpu": 1, "num_threads": 4},
        {"device_type": "cuda", "gpu_device_id": 0, "num_gpu": 2, "num_threads": 4},
        {"device_type": "cuda", "gpu_device_id": 0, "num_gpu": 1, "num_threads": 2},
        {
            "device_type": "cuda",
            "gpu_device_id": 0,
            "num_gpu": 1,
            "num_threads": 4,
            "gpu_platform_id": 0,
        },
    ],
)
def test_opencl_cpu_and_unlocked_devices_fail_cuda_gate(parameters: dict[str, object]) -> None:
    with pytest.raises(RuntimeError):
        _validate_cuda_configuration(parameters)


def test_only_required_nvidia_rtx_satisfies_device_gate() -> None:
    identity = _validate_nvidia_smi_output(f"{REQUIRED_NVIDIA_GPU}, 610.62, 0000:01:00.0")
    assert identity["name"] == REQUIRED_NVIDIA_GPU
    with pytest.raises(RuntimeError):
        _validate_nvidia_smi_output("Intel(R) Arc(TM) Graphics, 1.0, 0000:00:02.0")
    with pytest.raises(RuntimeError):
        _validate_nvidia_smi_output("NVIDIA GeForce RTX 4080, 610.62, 0000:01:00.0")
