#!/usr/bin/env bash
set -euo pipefail

script_path="$(realpath -- "${BASH_SOURCE[0]}")" || exit 1
cd -P -- "${script_path%/*}/.." || exit 1
mkdir -p artifacts/manifests

PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" \
    .venv/bin/python -m ad_diag.cli code-identity \
    > artifacts/manifests/source_code_identity.json
env -u PYTHONPATH .venv/bin/ad-diag code-identity \
    > artifacts/manifests/installed_code_identity.json
cmp artifacts/manifests/source_code_identity.json artifacts/manifests/installed_code_identity.json

PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" \
    .venv/bin/python -m ad_diag.cli --help > artifacts/manifests/source_entrypoint_help.txt
env -u PYTHONPATH .venv/bin/ad-diag --help > artifacts/manifests/installed_entrypoint_help.txt
grep -q 'Usage: python -m ad_diag.cli' artifacts/manifests/source_entrypoint_help.txt
grep -q 'Usage: ad-diag' artifacts/manifests/installed_entrypoint_help.txt
cmp <(tail -n +3 artifacts/manifests/source_entrypoint_help.txt) \
    <(tail -n +3 artifacts/manifests/installed_entrypoint_help.txt)
