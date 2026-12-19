# AD-DIAG

Offline, public-data-calibrated semi-synthetic advertising delivery diagnostic and recovery benchmark. It is not production telemetry, production advertiser evidence, or a claim of real-world lift.

## Execution modes

The phase registry hashes the [original v1.1 contract](docs/archive/protocol-v1.1.md) byte for byte. Preserve that input when comparing historical receipts.

| Mode | Coverage | Final data |
| --- | --- | --- |
| `smoke` | Deterministic fixtures | Closed |
| `standard` | Development E0 through E9 | Closed |
| `full` | 6,000 incidents and preflight | Closed |
| `locked` | E0 through E9, preflight, one E10 evaluation, then E11 | Single authorized transaction |

Run the full preflight from WSL2 or Linux with CUDA.

```bash
AD_DIAG_RUN_MODE=full .venv/bin/ad-diag run-all --profile full
```

Only `locked` permits E10. A failure after the irreversible start must remain a terminal failure. Resume earlier stages from verified manifests.

## WSL2 CUDA bootstrap requirements

GPU qualification is supported only through WSL2/Linux CUDA. Install
`torch==2.7.1+cu128` using `requirements-cu128.txt`, which explicitly adds the
official PyTorch CUDA 12.8 wheel index; the default PyPI index alone is not a
reproducible source for the local-version build.

Core LightGBM evidence requires LightGBM 4.7.0 built from source with
`USE_CUDA=ON`, CUDA Toolkit 12.8 at `/usr/local/cuda-12.8`, and NCCL
2.26.2+cuda12.8. A generic PyPI LightGBM wheel is not acceptable. Every core
training invocation must set `device_type="cuda"`; validation fails rather than
falling back to CPU. The clean Torch check is `scripts/verify_clean_torch_install.sh`.
