from __future__ import annotations

import copy
import inspect
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator, ValidationError

from ad_diag import e1_v3_population as population
from ad_diag.util import load_json, sha


def test_population_contract_and_schemas_are_closed_and_frozen() -> None:
    payload = population.contract()
    for path in (
        population.CONTRACT_SCHEMA_PATH,
        population.RECORD_SCHEMA_PATH,
        population.MANIFEST_SCHEMA_PATH,
    ):
        schema = load_json(path)
        Draft202012Validator.check_schema(schema)
        assert schema["additionalProperties"] is False
    assert payload["candidate_lock_sha256"] == sha(population.CANDIDATE_LOCK_PATH)
    assert payload["access_attestations"] == {
        "calibration_metrics_used": False,
        "e1_v2_validation_accessed": False,
        "e1_v3_validation_accessed": False,
        "E10_accessed": False,
        "E11_accessed": False,
    }


def test_record_schema_rejects_unknown_fields() -> None:
    schema = load_json(population.RECORD_SCHEMA_PATH)
    record = {
        "timestamp": "2036-01-07T00:00:00+00:00",
        "campaign_id": "E1V3VAL_000000_012345abcdef",
        "campaign_archetype": 0,
        "impressions": 1,
        "ctr": 0.1,
        "cvr": 0.2,
        "remaining_budget": 100.0,
        "cause": "CLEAN",
        "severity": 0.0,
        "fault_onset": None,
        "fault_end_exclusive": None,
    }
    Draft202012Validator(schema).validate(record)
    invalid = {**record, "hidden_label": "leak"}
    with pytest.raises(ValidationError):
        Draft202012Validator(schema).validate(invalid)


def test_allocation_is_deterministic_complete_and_fresh() -> None:
    payload = population.contract()
    first = population.allocations(payload)
    second = population.allocations(payload)
    assert first == second
    assert len(first) == 270
    assert len({item["campaign_id"] for item in first}) == 270
    assert all(str(item["campaign_id"]).startswith("E1V3VAL_") for item in first)
    fault_cells = {(item["cause"], item["severity"]) for item in first if not item["clean"]}
    assert len(fault_cells) == 9 * 20
    assert sum(bool(item["clean"]) for item in first) == 90


def test_read_only_population_verifier_cannot_parse_records() -> None:
    source = inspect.getsource(population.verify_population)
    assert "read_text" not in source
    assert "json.loads" not in source
    assert "read_json" not in source
    assert "read_parquet" not in source


def test_causal_generator_adapts_every_draw_to_the_new_master_seed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed: list[int] = []

    def fake_records(*_args: object):
        population.deterministic.philox_generator(2026090101, "campaign", 0, "supply")
        yield {"row": 1}

    original = population.deterministic.philox_generator

    def recording_generator(seed: int, *_args: object):
        observed.append(seed)
        return object()

    monkeypatch.setattr(population.deterministic, "philox_generator", recording_generator)
    monkeypatch.setattr(population.causal, "campaign_records", fake_records)
    allocation = population.causal.Allocation("campaign", "SUPPLY_COLLAPSE", 0.2, 100, "new")
    anchor = population.causal.AnchorProfile(1.0, 0.1, 0.2, 100.0, 28.0, 1.0)
    assert population._fresh_campaign_records(
        anchor, allocation, population.datetime(2036, 1, 7, tzinfo=population.timezone.utc)
    ) == [{"row": 1}]
    assert observed == [population.NEW_MASTER_SEED]
    monkeypatch.setattr(population.deterministic, "philox_generator", original)


def test_constructor_resumes_only_hash_verified_shards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = copy.deepcopy(dict(population.contract()))
    root = tmp_path / "e1_v3_validation"
    lock = tmp_path / "candidate_lock.json"
    lock.write_text("lock", encoding="utf-8")
    monkeypatch.setattr(population, "POPULATION_ROOT", root)
    monkeypatch.setattr(population, "MANIFEST_PATH", root / "completion_manifest.json")
    monkeypatch.setattr(population, "CANDIDATE_LOCK_PATH", lock)
    payload["candidate_lock_sha256"] = sha(lock)
    monkeypatch.setattr(population, "authorize", lambda *_args: payload)
    anchor = population.causal.AnchorProfile(1.0, 0.1, 0.2, 100.0, 28.0, 1.0)
    monkeypatch.setattr(
        population,
        "_anchors",
        lambda values: {str(item["campaign_id"]): anchor for item in values},
    )
    calls: list[str] = []

    def interrupted_write(path: Path, *_args: object) -> dict[str, object]:
        if len(calls) == 3:
            raise RuntimeError("simulated interruption")
        calls.append(path.name)
        path.write_bytes(path.name.encode())
        return {"path": path.name, "size": path.stat().st_size, "sha256": sha(path), "rows": 2688}

    monkeypatch.setattr(population, "_write_shard", interrupted_write)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        population.construct("f" * 40, "c" * 64)
    assert len(calls) == 3

    resumed: list[str] = []

    def resumed_write(path: Path, *_args: object) -> dict[str, object]:
        resumed.append(path.name)
        path.write_bytes(path.name.encode())
        return {"path": path.name, "size": path.stat().st_size, "sha256": sha(path), "rows": 2688}

    monkeypatch.setattr(population, "_write_shard", resumed_write)
    result = population.construct("f" * 40, "c" * 64)
    assert len(resumed) == 267
    assert result["status"] == "VERIFIED"
    assert result["validation_records_opened_by_verifier"] is False
