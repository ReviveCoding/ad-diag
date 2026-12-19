#!/usr/bin/env bash
set -euo pipefail

script_path="$(realpath -- "${BASH_SOURCE[0]}")" || exit 1
cd -P -- "${script_path%/*}/.." || exit 1
mkdir -p artifacts/probes
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
.venv/bin/python - <<'PY'
import json
import os
import zipfile
from pathlib import Path

from ad_diag.criteo_profile import ARCHIVE, EXPECTED_SHA256, verify_archive


def atomic_write(path: Path, value: bytes) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        stream.write(value)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


listing = verify_archive(ARCHIVE)
atomic_write(
    Path("artifacts/probes/criteo_zip_listing.json"),
    (json.dumps(listing, indent=2, sort_keys=True) + "\n").encode(),
)
atomic_write(
    Path("artifacts/probes/criteo_zip_integrity.txt"),
    f"PASS\nsha256={EXPECTED_SHA256}\n".encode(),
)
with zipfile.ZipFile(ARCHIVE) as bundle:
    atomic_write(Path("artifacts/probes/criteo_README.md"), bundle.read("README.md"))
PY
