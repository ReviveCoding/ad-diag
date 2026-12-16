# AD-DIAG

Offline, public-data-calibrated semi-synthetic advertising delivery diagnostic and recovery benchmark. It is not production telemetry, production advertiser evidence, or a claim of real-world lift.

Run from WSL2/Linux CUDA:

```bash
AD_DIAG_RUN_MODE=full .venv/bin/ad-diag run-all --profile full
```

`full` runs E0--E9 and pre-final preflight only. E10 is only authorized in `locked` mode.
# WSL2 CUDA bootstrap requirements

GPU qualification is supported only through WSL2/Linux CUDA. Install
`torch==2.7.1+cu128` using `requirements-cu128.txt`, which explicitly adds the
official PyTorch CUDA 12.8 wheel index; the default PyPI index alone is not a
reproducible source for the local-version build.

Core LightGBM evidence requires LightGBM 4.7.0 built from source with
`USE_CUDA=ON`, CUDA Toolkit 12.8 at `/usr/local/cuda-12.8`, and NCCL
2.26.2+cuda12.8. A generic PyPI LightGBM wheel is not acceptable. Every core
training invocation must set `device_type="cuda"`; validation fails rather than
falling back to CPU. The clean Torch check is `scripts/verify_clean_torch_install.sh`.

## Optional A2A diagnostics

Run the B4 orchestrator and its four specialists over local A2A 1.0 JSON-RPC.
The [A2A guide](docs/A2A.md) covers setup, an HTTP demo, deterministic parity
tests and a read-only replay using original Qwen caches. These commands are
separate from the research phases.
