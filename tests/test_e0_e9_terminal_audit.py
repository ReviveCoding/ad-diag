from __future__ import annotations

from pathlib import Path

from jsonschema import Draft202012Validator

from ad_diag import e1_v3_evaluation as evaluation
from ad_diag.util import ROOT, load_json, sha

AUDIT_PATH = ROOT / "artifacts/manifests/e0_e9_terminal_audit.json"
SCHEMA_PATH = ROOT / "artifacts/manifests/e0_e9_terminal_audit_schema.json"

RESULT_HASHES = {
    "E0": "895fb0ae11642cc23930239104cebf384f97ba4ca07313eb1ee18b5f47589f55",
    "E1": "348ac9f2558b13a8042bd72a9d3606ab62ccf2e3e652cdb3ec0773e3a11c8b9b",
    "E2": "a346a0c50daa33d1dcdef7d6729061b1d67d3c511d571f4fe10cc1a4bfa79039",
    "E3": "51ed4ea5039524cf2c0d9c585733282bfc41fe1c376d22f0e6b93f3743fa65e8",
    "E4": "7bf30ea1aa53cdf2551d7b1785157bc427ee19db2b34de23b540718c51eb00f9",
    "E5": "6841af38b26157b170d12e6656b40a627629e843156e6c60cc4fc03e8b9074ca",
    "E6": "433ebb930e4279bbd91859ee90130a0b27e2ec5ee226e064ab0833cfb23d082f",
    "E7": "3324713c7c2e786ae7f74570dd4fe590aafc3e40ed5990d0a5031762a8647cc6",
    "E8": "e2f537bc112d83cf417387b70b07f3b38a81f6d63bb89c48ff0946c57c3c723d",
    "E9": "b7daeac462d0f030becb0e5f20198ca50a8747853491ad3a794c05521ed4b9a5",
}


def test_terminal_audit_is_closed_and_e1_v3_is_immutable() -> None:
    schema = load_json(SCHEMA_PATH)
    audit = load_json(AUDIT_PATH)
    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema).validate(audit)
    assert schema["additionalProperties"] is False

    verified = evaluation.verify_result()
    terminal = audit["e1_v3"]
    assert verified["status"] == "VERIFIED"
    assert verified["validation_access_count"] == 1
    assert terminal["result_sha256"] == sha(evaluation.RESULT_PATH)
    assert terminal["claim_sha256"] == sha(evaluation.LEDGER_PATH)
    assert terminal["accessed_sha256"] == sha(evaluation._terminal_path("accessed"))
    assert terminal["complete_sha256"] == sha(evaluation._terminal_path("complete"))


def test_historical_e0_e9_results_and_registry_evidence_remain_bound() -> None:
    for stage, expected_hash in RESULT_HASHES.items():
        result_path = ROOT / f"artifacts/experiments/{stage}/result.json"
        result = load_json(result_path)
        assert sha(result_path) == expected_hash
        assert result["final_splits_accessed"] is False
        assert all((ROOT / str(path)).is_file() for path in result["registry_artifacts"])
        failed = [name for name, passed in result["acceptance"].items() if not passed]
        if stage == "E1":
            assert result["status"] == "ITERATE"
            assert failed == ["detector_gate"]
        else:
            assert result["status"] == "PASS"
            assert failed == []


def test_terminal_status_distinguishes_historical_e1_from_e1_v3() -> None:
    audit = load_json(AUDIT_PATH)
    assert audit["e0_e9"] == {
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
    verification = audit["verification"]
    assert verification["missing_artifacts"] == 0
    assert verification["empty_pass_artifacts"] == 0
    assert verification["legacy_hash_mismatches"] == ["E1:src/ad_diag/detectors.py"]


def test_terminal_report_is_present_and_does_not_claim_protected_access() -> None:
    report = Path(ROOT / "artifacts/reports/E0_E9_TERMINAL_AUDIT_20260907.md").read_text(
        encoding="utf8"
    )
    assert "E1-v3 is **FAIL**" in report
    assert "E1-v2 remains immutable historical" in report
    assert "E10 and E11 remain outside scope and were not accessed" in report
