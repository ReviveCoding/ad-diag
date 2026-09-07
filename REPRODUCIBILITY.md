# Reproducibility

AD-DIAG development and GPU qualification use WSL2/Linux. The authenticated
environment is Python 3.10, CUDA Toolkit 12.8 at `/usr/local/cuda-12.8`,
`torch==2.7.1+cu128`, NCCL `2.26.2-1+cuda12.8`, and a source-built
LightGBM 4.7.0 CUDA library compiled for NVIDIA compute capability 8.9. The
accepted native LightGBM library SHA-256 is
`301c2199de0bc2d5e40dfd45bcdeb0241ff3a7c32a26dccc8835d368b4e42cb9`.
A PyPI LightGBM wheel, OpenCL backend, CPU fallback, another GPU, or another
native-library hash is not valid scientific execution evidence.

Create the environment from a clean WSL shell:

```bash
cd /mnt/c/Users/bjw-0/Downloads/ad-diag
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements-cu128.txt
```

Install NCCL 2.26.2 from NVIDIA's CUDA 12 package repository, then build
LightGBM 4.7.0 from its signed/tagged source checkout. Configure CMake with
`-DUSE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89`, install that build into the
environment, and verify the resulting native library hash against the value
above. Finally install the project and remaining pinned runtime tools without
replacing Torch or LightGBM:

```bash
python -m pip install -e .
python -m pip install \
  transformers==5.16.1 sentence-transformers==6.0.1 accelerate==1.14.0 \
  huggingface-hub==1.29.0 scipy ruptures duckdb polars pyarrow requests \
  pytest ruff mypy build
python -m pip check
```

Verify both execution paths so an older installed package cannot shadow the
source tree:

```bash
PYTHONPATH=src python -m ad_diag.cli --help
env -u PYTHONPATH ad-diag --help
scripts/verify_entrypoints.sh
scripts/verify_clean_torch_install.sh
scripts/verify_inference_stack.sh
```

Run repository checks with no test deselection:

```bash
ruff format --check src tests
ruff check src tests
mypy src
PYTHONPATH=src pytest -q
python -m build
```

All phase artifacts use atomic publication and SHA-256 manifests. An unset
`AD_DIAG_RUN_MODE` means `full`; `full` permits only non-final E0--E9 work.
Never run the protected final phase except through its separately authorized
locked workflow. Raw data and generated benchmark caches are intentionally
ignored by Git.
