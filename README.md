# AD-DIAG

Offline, public-data-calibrated semi-synthetic advertising delivery diagnostic and recovery benchmark. It is not production telemetry, production advertiser evidence, or a claim of real-world lift.

## Simulation profiles and final evaluation

The phase registry hashes the [original v1.1 contract](docs/archive/protocol-v1.1.md) byte for byte. Preserve that input when comparing historical receipts.

The [simulator](src/ad_diag/simulator/core.py) defines six splits. The [development pipeline](src/ad_diag/pipeline.py) generates only training, development, calibration and policy incidents. Both final splits stay closed.

| Simulator profile | Nonfinal incidents | `run-all` support |
| --- | ---: | --- |
| `smoke` | 300 | Simulator only |
| `standard` | 2,250 | Simulator only |
| `full` | 4,500 | E0 through E9, preflight, reports and evidence checks |

Run the full development sequence from WSL2 or Linux with CUDA.

```bash
AD_DIAG_RUN_MODE=full .venv/bin/ad-diag run-all --profile full
```

To check existing E0 through E9 results without rerunning experiments, use `.venv/bin/ad-diag final preflight`. Use a separate checkout to preserve prior evidence because this command replaces `artifacts/locked/pre_final_manifest.json`.

The planned `locked` workflow is unavailable. Even with `AD_DIAG_RUN_MODE=locked`, the [CLI](src/ad_diag/cli.py) rejects `final lock`, `final evaluate` and E10. The E11 handler records `NOT_RUN`. A `READY` preflight does not authorize final evaluation.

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
