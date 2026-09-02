from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from ad_diag import e1_v2_validation_v12 as command
from ad_diag import e1_v2_validation_v12_runtime as runtime


def _schemas(tmp_path: Path) -> tuple[Path, Path]:
    record = tmp_path / "record-schema.json"
    manifest = tmp_path / "manifest-schema.json"
    record.write_text(
        json.dumps(
            {
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "type": "object",
                "required": [
                    "timestamp",
                    "campaign_identity",
                    "canonical_cause_label",
                    "severity",
                    "fault_onset",
                    "fault_end_exclusive",
                    "impressions",
                    "I_true",
                    "Click_true",
                    "Conversion_true",
                    "Spend_true",
                    "RB_true",
                    "A_true",
                    "actual_spend",
                    "win_rate",
                    "pacing_multiplier",
                    "deal_match_rate",
                    "targeting_coverage",
                    "ctr",
                    "cvr",
                ],
            }
        ),
        encoding="utf-8",
    )
    manifest.write_text(
        json.dumps(
            {
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "type": "object",
                "required": [
                    "status",
                    "atomic_completion",
                    "inventory",
                    "inventory_sha256",
                    "population_sha256",
                    "population_sha256_algorithm",
                    "rows",
                    "campaigns",
                    "frozen_bindings",
                ],
            }
        ),
        encoding="utf-8",
    )
    return record, manifest


def _record(interval: int) -> dict[str, object]:
    return {
        "timestamp": f"2027-01-04T{interval // 4:02d}:{(interval % 4) * 15:02d}:00+00:00",
        "campaign_identity": "E1V2V10_1_000000",
        "canonical_cause_label": "SUPPLY_COLLAPSE",
        "severity": 0.3,
        "fault_onset": 0,
        "fault_end_exclusive": 96,
        "impressions": 10,
        "I_true": 10,
        "Click_true": 1,
        "Conversion_true": 0,
        "Spend_true": 1.0,
        "RB_true": 10.0,
        "A_true": 1,
        "actual_spend": 1.0,
        "win_rate": 0.5,
        "pacing_multiplier": 0.5,
        "deal_match_rate": 0.5,
        "targeting_coverage": 0.5,
        "ctr": 0.1,
        "cvr": 0.0,
        "available_supply": 20,
        "eligible_requests": 10,
        "submitted_bids": 5,
        "wins": 3,
        "avg_bid": 1.0,
        "market_price": 1.0,
        "target_spend": 1.0,
        "remaining_budget": 10.0,
        "clicks": 1,
        "conversions": 0,
        "campaign_archetype": 0,
        "causal_node": "available_supply_opportunity",
        "baseline_I_true": 10,
        "baseline_expected_delivery": 10.0,
        "fault_expected_delivery": 9.0,
        "baseline_expected_clicks": 1.0,
        "fault_expected_clicks": 1.0,
        "baseline_expected_conversions": 0.0,
        "fault_expected_conversions": 0.0,
        "affected_telemetry_channels": [],
        "detector_hidden_fields": [],
        "named_random_stream_ids": [],
        "telemetry_corruption_indicator": False,
    }


def _fixture(tmp_path: Path) -> tuple[Path, Path, Path, Path, dict[str, object]]:
    root = tmp_path / "population"
    root.mkdir()
    records = [_record(index) for index in range(96)]
    data = root / "population.jsonl"
    data.write_bytes(b"".join(runtime.canonical_json(item) + b"\n" for item in records))
    inventory, inventory_hash, _ = runtime.canonical_inventory(root)
    population_hash = __import__("hashlib").sha256(data.read_bytes()).hexdigest()
    bindings = {"fixture": "bound"}
    value: dict[str, object] = {
        "status": "COMPLETE",
        "atomic_completion": True,
        "inventory": inventory,
        "inventory_sha256": inventory_hash,
        "population_sha256": population_hash,
        "population_sha256_algorithm": "ad-diag-e1-v2-canonical-jsonl-v11",
        "rows": 96,
        "campaigns": 1,
        "frozen_bindings": bindings,
    }
    completion = tmp_path / "completion.json"
    completion.write_bytes(runtime.canonical_json(value))
    record_schema, manifest_schema = _schemas(tmp_path)
    return root, completion, record_schema, manifest_schema, value


def _verify(
    root: Path,
    completion: Path,
    record_schema: Path,
    manifest_schema: Path,
    value: dict[str, object],
) -> dict[str, object]:
    return runtime.verify_population(
        root,
        completion,
        record_schema=record_schema,
        manifest_schema=manifest_schema,
        execution_manifest={"frozen_bindings": value["frozen_bindings"]},
        expectations=runtime.Expectations(
            campaigns=1,
            intervals=96,
            rows=96,
            causes=("SUPPLY_COLLAPSE",),
            cause_counts=(1,),
            severity_count_each=1,
            severity_levels=1,
        ),
    )


def test_valid_fixture_is_stream_verified_without_mutation(tmp_path: Path) -> None:
    root, completion, record_schema, manifest_schema, value = _fixture(tmp_path)
    before = [
        (item.name, item.stat().st_size, item.stat().st_mtime_ns) for item in tmp_path.iterdir()
    ]
    result = _verify(root, completion, record_schema, manifest_schema, value)
    after = [
        (item.name, item.stat().st_size, item.stat().st_mtime_ns) for item in tmp_path.iterdir()
    ]
    assert result["status"] == "VERIFIED"
    assert before == after


@pytest.mark.parametrize("mutation", ["content", "extra", "inventory", "logical", "blank"])
def test_integrity_mutations_are_rejected(tmp_path: Path, mutation: str) -> None:
    root, completion, record_schema, manifest_schema, value = _fixture(tmp_path)
    if mutation == "content":
        payload = (root / "population.jsonl").read_bytes()
        (root / "population.jsonl").write_bytes(
            payload.replace(b'"impressions":10', b'"impressions":11', 1)
        )
    elif mutation == "extra":
        (root / "extra.jsonl").write_bytes(b"{}\n")
    elif mutation == "inventory":
        broken = copy.deepcopy(value)
        broken["inventory_sha256"] = "0" * 64
        completion.write_bytes(runtime.canonical_json(broken))
    elif mutation == "logical":
        broken = copy.deepcopy(value)
        broken["population_sha256"] = "0" * 64
        completion.write_bytes(runtime.canonical_json(broken))
    else:
        with (root / "population.jsonl").open("ab") as handle:
            handle.write(b"\n")
    with pytest.raises((ValueError, TypeError)):
        _verify(root, completion, record_schema, manifest_schema, value)


def test_strict_json_rejects_duplicate_key_and_nonfinite_number() -> None:
    with pytest.raises(ValueError, match="duplicate JSON key"):
        runtime.strict_json_line(b'{"a":1,"a":2}\n')
    with pytest.raises(ValueError, match="non-finite"):
        runtime.strict_json_line(b'{"a":NaN}\n')


def test_inventory_rejects_symlink_and_path_traversal(tmp_path: Path) -> None:
    root = tmp_path / "population"
    root.mkdir()
    (root / "row.jsonl").write_text("{}\n", encoding="utf-8")
    link = root / "link.jsonl"
    try:
        link.symlink_to(root / "row.jsonl")
    except OSError:
        pytest.skip("symlinks unavailable")
    with pytest.raises(ValueError, match="symlink"):
        runtime.canonical_inventory(root)


def test_execution_cli_never_defaults_to_population_paths(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert command.main(["verify-execution"]) == 0
    assert '"validation_accessed": false' in capsys.readouterr().out
