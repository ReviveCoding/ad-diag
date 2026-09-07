from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from pathlib import Path, PurePosixPath
from typing import Any

from jsonschema import Draft202012Validator, validate

ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = ROOT / "artifacts" / "manifests"
MAX_TRACKED_BYTES = 5 * 1024 * 1024

FORBIDDEN_PREFIXES = (
    ".venv/",
    ".cache/",
    "artifacts/cache/",
    "artifacts/experiments/E1_v3/",
    "artifacts/experiments/E10/",
    "artifacts/experiments/E11/",
    "data/external/",
    "data/prepared/",
    "data/raw/",
)
FORBIDDEN_SUFFIXES = (
    ".bin",
    ".ckpt",
    ".gz",
    ".key",
    ".onnx",
    ".p12",
    ".parquet",
    ".pem",
    ".pfx",
    ".pt",
    ".pth",
    ".safetensors",
    ".whl",
    ".zip",
)
SECRET_PATTERNS = {
    "private-key-header": re.compile(rb"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    "GitHub-fine-grained-token": re.compile(rb"github_pat_[A-Za-z0-9_]{20,}"),
    "GitHub-token": re.compile(rb"gh[opusr]_[A-Za-z0-9]{30,}"),
    "AWS-access-key": re.compile(rb"AKIA[0-9A-Z]{16}"),
    "Slack-token": re.compile(rb"xox[baprs]-[A-Za-z0-9-]{10,}"),
    "OpenAI-style-secret": re.compile(rb"sk-[A-Za-z0-9_-]{32,}"),
}
HOSTED_ABSENT_PATHS = (
    "artifacts/experiments/E1_v3",
    "artifacts/experiments/E10",
    "artifacts/experiments/E11",
    "data/final/E10",
    "data/final/E11",
    "data/prepared/e1_v3_validation",
)


def load_json(relative: str) -> dict[str, Any]:
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tracked_paths() -> list[str]:
    output = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT, stderr=subprocess.STDOUT)
    return sorted(path for path in output.decode("utf-8").split("\0") if path)


def verify_tracked_content(paths: list[str]) -> None:
    failures: list[str] = []
    for relative in paths:
        normalized = PurePosixPath(relative).as_posix()
        parts = PurePosixPath(normalized).parts
        lower = normalized.lower()
        path = ROOT / relative
        if normalized.startswith(FORBIDDEN_PREFIXES):
            failures.append(f"forbidden tracked prefix: {normalized}")
        if any(part.upper() in {"E10", "E11"} for part in parts):
            failures.append(f"protected E10/E11 path is tracked: {normalized}")
        if lower.endswith(FORBIDDEN_SUFFIXES):
            failures.append(f"forbidden tracked file type: {normalized}")
        if PurePosixPath(normalized).name.startswith(".env") and normalized != ".env.example":
            failures.append(f"environment file is tracked: {normalized}")
        if path.stat().st_size > MAX_TRACKED_BYTES:
            failures.append(f"tracked file exceeds 5 MiB: {normalized}")
        content = path.read_bytes()
        for label, pattern in SECRET_PATTERNS.items():
            if pattern.search(content):
                failures.append(f"possible {label} in tracked file: {normalized}")
    if failures:
        raise SystemExit("tracked-content guard failed:\n" + "\n".join(failures))


def verify_json_and_schemas(paths: list[str]) -> None:
    json_paths = [path for path in paths if path.endswith(".json")]
    documents: dict[str, Any] = {}
    for relative in json_paths:
        documents[relative] = json.loads((ROOT / relative).read_text(encoding="utf-8"))
    schema_paths = [path for path in json_paths if "schema" in PurePosixPath(path).stem]
    for relative in schema_paths:
        Draft202012Validator.check_schema(documents[relative])

    pairs = (
        (
            "artifacts/manifests/e0_e9_terminal_audit.json",
            "artifacts/manifests/e0_e9_terminal_audit_schema.json",
        ),
        (
            "artifacts/manifests/e1_v3_permitted_work_identity_inventory.json",
            "artifacts/manifests/e1_v3_permitted_work_identity_inventory_schema.json",
        ),
    )
    for document_path, schema_path in pairs:
        validate(instance=documents[document_path], schema=documents[schema_path])


def verify_identity_inventory() -> None:
    inventory_path = MANIFESTS / "e1_v3_permitted_work_identity_inventory.json"
    inventory = load_json("artifacts/manifests/e1_v3_permitted_work_identity_inventory.json")
    schema_path = MANIFESTS / "e1_v3_permitted_work_identity_inventory_schema.json"
    if inventory["inventory_schema_sha256"] != sha256(schema_path):
        raise SystemExit("identity inventory schema hash mismatch")
    for relative, expected in inventory["tracked_files"].items():
        actual = sha256(ROOT / relative)
        if actual != expected:
            raise SystemExit(f"identity inventory mismatch: {relative}")
    if not inventory_path.is_file():
        raise SystemExit("identity inventory is absent")

    terminal = load_json("artifacts/manifests/e0_e9_terminal_audit.json")
    e1 = terminal["e1_v3"]
    generated = inventory["generated_immutable_artifacts"]
    expected_links = {
        "candidate_lock": e1["candidate_lock_sha256"],
        "population_manifest": e1["population_manifest_sha256"],
        "one_shot_claim": e1["claim_sha256"],
        "one_shot_accessed": e1["accessed_sha256"],
        "one_shot_complete": e1["complete_sha256"],
        "result": e1["result_sha256"],
    }
    if any(generated[key] != expected for key, expected in expected_links.items()):
        raise SystemExit("terminal audit and immutable artifact inventory disagree")
    access = inventory["access_attestations"]
    if access != {"validation_access_count": 1, "E10_accessed": False, "E11_accessed": False}:
        raise SystemExit("identity inventory access attestations changed")
    if (
        e1["status"] != "VERIFIED"
        or e1["disposition"] != "FAIL"
        or e1["selected_family"] != "D0"
        or e1["validation_access_count"] != 1
        or e1["all_mandatory_gates_pass"] is not False
    ):
        raise SystemExit("terminal E1-v3 classification changed")
    expected_e0_e9 = {
        "E0": "PASS",
        "E1": "FAIL",
        "E2": "PASS",
        "E3": "PASS",
        "E4": "PASS",
        "E5": "PASS",
        "E6": "PASS",
        "E7": "PASS",
        "E8": "PASS",
        "E9": "PASS",
    }
    if terminal["e0_e9"] != expected_e0_e9:
        raise SystemExit("terminal E0-E9 status matrix changed")
    if terminal["access_attestations"] != {"E10_accessed": False, "E11_accessed": False}:
        raise SystemExit("terminal protected-access attestations changed")


def verify_local_gpu_evidence() -> None:
    closure = load_json("artifacts/manifests/engineering_verification_closure.json")
    cuda = closure["cuda"]
    lightgbm = closure["lightgbm"]
    build = lightgbm["lightgbm_build"]
    if (
        closure["status"] != "PASS"
        or closure["protected_splits_accessed"] is not False
        or cuda
        != {
            "available": True,
            "cuda_version": "12.8",
            "gpu": "NVIDIA GeForce RTX 4090 Laptop GPU",
            "version": "2.7.1+cu128",
        }
        or lightgbm["status"] != "PASS"
        or lightgbm["backend"] != "cuda"
        or lightgbm["lightgbm_version"] != "4.7.0"
        or build["library_sha256"]
        != "301c2199de0bc2d5e40dfd45bcdeb0241ff3a7c32a26dccc8835d368b4e42cb9"
        or lightgbm["parameters"]["device_type"] != "cuda"
        or lightgbm["parameters"]["gpu_device_id"] != 0
        or lightgbm["parameters"]["num_gpu"] != 1
    ):
        raise SystemExit("committed local CUDA evidence is inconsistent")


def verify_evidence_manifest() -> None:
    evidence = load_json("artifacts/manifests/evidence_verification.json")
    expected_statuses = {f"E{index}": "PASS" for index in range(10)}
    expected_statuses["E1"] = "ITERATE"
    if (
        evidence["status"] != "HOLD"
        or evidence["experiment_statuses"] != expected_statuses
        or evidence["missing"]
        or evidence["empty_pass_artifacts"]
        or evidence["missing_registry_artifacts"]
        or evidence["hash_mismatches"] != ["E1:src/ad_diag/detectors.py"]
        or evidence["protected_splits_accessed"] is not False
    ):
        raise SystemExit("tracked historical evidence manifest changed unexpectedly")


def verify_hosted_absence() -> None:
    if os.environ.get("GITHUB_ACTIONS") != "true":
        print("Local run: hosted-checkout exact-path absence check deferred.")
        return
    present = [relative for relative in HOSTED_ABSENT_PATHS if (ROOT / relative).exists()]
    if present:
        raise SystemExit(
            "protected or local-only paths present in hosted checkout: " + ", ".join(present)
        )


def main() -> int:
    paths = tracked_paths()
    verify_tracked_content(paths)
    print(f"PASS tracked-content guard ({len(paths)} files)")
    verify_json_and_schemas(paths)
    print("PASS tracked JSON parsing, schema definitions, and terminal manifest validation")
    verify_identity_inventory()
    print("PASS E1-v3 identity inventory, one-shot count, terminal FAIL, and E0-E9 matrix")
    verify_local_gpu_evidence()
    print("PASS committed local RTX/CUDA/LightGBM evidence (structural verification only)")
    verify_evidence_manifest()
    print("PASS tracked historical evidence manifest")
    verify_hosted_absence()
    print("PASS hosted protected-path boundary")
    print("No validation evaluator, production dataset, live GPU test, E10, or E11 was accessed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
