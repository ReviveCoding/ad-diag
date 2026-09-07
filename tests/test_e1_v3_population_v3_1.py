from __future__ import annotations

import copy
import inspect
from contextlib import contextmanager
from pathlib import Path

import pandas as pd
import pytest
from jsonschema import Draft202012Validator

from ad_diag import e1_v3_population as v3
from ad_diag import e1_v3_population_v3_1 as amendment
from ad_diag.util import load_json, sha


def _anchor(value: float = 100.0) -> amendment.causal.AnchorProfile:
    return amendment.causal.AnchorProfile(1.0, 0.1, 0.2, value, 28.0, 1.0)


def _entry(cause: str = "BUDGET_EXHAUSTION", severity: float = 0.44) -> dict[str, object]:
    return {
        "ordinal": 17,
        "campaign_id": "E1V3VAL_000017_012345abcdef",
        "cause": cause,
        "severity": severity,
        "onset": 1344,
        "clean": False,
    }


def test_contract_and_output_schema_are_closed_and_identity_bound() -> None:
    payload = amendment.contract()
    assert payload["scope_disclosure"] == {
        "prospective_to_validation": True,
        "late_bound_after_candidate_selection": True,
        "candidate_selection_modified": False,
        "validation_records_used": False,
        "validation_outcomes_used": False,
    }
    for path in (amendment.CONTRACT_SCHEMA_PATH, amendment.MANIFEST_SCHEMA_PATH):
        schema = load_json(path)
        Draft202012Validator.check_schema(schema)
        assert schema["additionalProperties"] is False
    assert payload["identities"]["candidate_lock_sha256"] == sha(amendment.CANDIDATE_LOCK_PATH)


def test_allocation_preserves_every_v3_campaign_cell_and_onset() -> None:
    payload = amendment.contract()
    assert amendment.allocations(payload) == v3.allocations({"population": payload["population"]})


def test_attempt_zero_is_the_exact_v3_anchor_draw() -> None:
    entries = amendment.allocations(amendment.contract())
    criteo, bat = amendment._anchor_tables()
    historical = v3._anchors(entries)
    for entry in (entries[0], entries[17], entries[179], entries[269]):
        profile = amendment._profile_for_attempt(entry, 0, criteo, bat)
        assert profile == historical[str(entry["campaign_id"])]


def test_ordinal_17_failure_shape_is_a_frozen_ineligibility(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [{"A_true": 1}] * (1344 + amendment.FAULT_INTERVALS)
    monkeypatch.setattr(amendment, "_fresh_campaign_records", lambda *_args, **_kw: rows)
    assert amendment.candidate_passes_frozen_eligibility(_anchor(1_000_000.0), _entry()) is False


def test_rejection_sampler_advances_and_resume_reverifies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entry = _entry()
    attempts: list[int] = []

    def profile_for_attempt(*_args: object) -> amendment.causal.AnchorProfile:
        attempt = int(_args[1])
        attempts.append(attempt)
        return _anchor(float(attempt))

    monkeypatch.setattr(amendment, "_profile_for_attempt", profile_for_attempt)
    monkeypatch.setattr(
        amendment,
        "candidate_passes_frozen_eligibility",
        lambda profile, _entry: profile.initial_budget >= 2.0,
    )
    state = {"accepted_anchors": {}, "completed": {}}
    state_path = tmp_path / "state.json"
    profiles, evidence = amendment._select_anchors(
        [entry], pd.DataFrame(), pd.DataFrame(), state, state_path
    )
    assert evidence[0]["attempt"] == 2
    assert profiles[str(entry["campaign_id"])].initial_budget == 2.0
    attempts.clear()
    amendment._select_anchors([entry], pd.DataFrame(), pd.DataFrame(), state, state_path)
    assert attempts == [2]


def test_unexpected_eligibility_error_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [{}] * (1344 + amendment.FAULT_INTERVALS)
    monkeypatch.setattr(amendment, "_fresh_campaign_records", lambda *_args, **_kw: rows)
    monkeypatch.setattr(
        amendment.causal,
        "validate_no_op",
        lambda *_args: (_ for _ in ()).throw(ValueError("structural corruption")),
    )
    with pytest.raises(ValueError, match="structural corruption"):
        amendment.candidate_passes_frozen_eligibility(_anchor(), _entry())


def test_protected_path_barrier_uses_exact_non_traversing_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(amendment, "ROOT", tmp_path)
    monkeypatch.setattr(amendment, "PROTECTED_RELATIVE_PATHS", ("protected",))
    amendment.protected_paths_absent()
    (tmp_path / "protected").mkdir()
    with pytest.raises(PermissionError, match="protected"):
        amendment.protected_paths_absent()


def test_staging_identity_is_versioned_and_not_the_v3_failed_path(tmp_path: Path) -> None:
    original = amendment.POPULATION_ROOT
    try:
        amendment.POPULATION_ROOT = tmp_path / "e1_v3_validation"
        path = amendment._staging_path("a" * 64)
    finally:
        amendment.POPULATION_ROOT = original
    assert path.name == ".e1_v3_validation.staging-v3_1-aaaaaaaaaaaaaaaa"
    assert path.name != ".e1_v3_validation.staging-01b6d9461899e52be"


def test_output_state_barrier_refuses_duplicate_claim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = tmp_path / "ledger.json"
    result = tmp_path / "result.json"
    monkeypatch.setattr(amendment, "LEDGER_PATH", ledger)
    monkeypatch.setattr(amendment, "RESULT_PATH", result)
    amendment.output_state_absent()
    ledger.write_text("claimed", encoding="utf8")
    with pytest.raises(FileExistsError, match="ledger or result"):
        amendment.output_state_absent()


def test_resume_rejects_corrupt_completed_shard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = copy.deepcopy(dict(amendment.contract()))
    entries = amendment.allocations(payload)
    root = tmp_path / "e1_v3_validation"
    monkeypatch.setattr(amendment, "POPULATION_ROOT", root)
    monkeypatch.setattr(amendment, "MANIFEST_PATH", root / "completion_manifest.json")
    monkeypatch.setattr(amendment, "authorize", lambda *_args: payload)
    profile = _anchor()
    evidence = [
        {
            "ordinal": item["ordinal"],
            "campaign_id": item["campaign_id"],
            "attempt": 0,
            "profile_sha256": amendment._profile_hash(profile),
        }
        for item in entries
    ]
    monkeypatch.setattr(
        amendment,
        "_select_anchors",
        lambda *_args: ({str(item["campaign_id"]): profile for item in entries}, evidence),
    )
    monkeypatch.setattr(amendment, "_anchor_tables", lambda: (pd.DataFrame(), pd.DataFrame()))

    @contextmanager
    def singleton(*_args: object):
        yield {"locked": True}

    monkeypatch.setattr(amendment.causal, "production_singleton", singleton)
    calls = 0

    def interrupted(path: Path, *_args: object) -> dict[str, object]:
        nonlocal calls
        if calls == 2:
            raise RuntimeError("interrupted")
        calls += 1
        path.write_bytes(path.name.encode())
        return {"path": path.name, "size": path.stat().st_size, "sha256": sha(path), "rows": 2688}

    monkeypatch.setattr(amendment, "_write_shard", interrupted)
    with pytest.raises(RuntimeError, match="interrupted"):
        amendment.construct("f" * 40, "c" * 64)
    staging = amendment._staging_path("c" * 64)
    first = staging / "campaign-000000.jsonl"
    first.write_bytes(b"corrupt")
    with pytest.raises(RuntimeError, match="checkpoint mismatch"):
        amendment.construct("f" * 40, "c" * 64)


def test_source_has_no_detector_or_metric_path_and_uses_singleton() -> None:
    source = inspect.getsource(amendment.construct)
    assert "evaluate_candidate" not in source
    assert "acceptance_gates" not in source
    assert "production_singleton" in source
    verifier = inspect.getsource(amendment.verify_population)
    assert "candidate_lock" in verifier
    assert "detector_performance_computed" in verifier
