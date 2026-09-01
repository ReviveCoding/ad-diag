import json
from pathlib import Path

import pytest

from ad_diag.criteo_profile import validate_completed_profile
from ad_diag.pipeline import FEATURE_NAMES
from ad_diag.util import load_json


def test_feature_schema_excludes_leakage_fields() -> None:
    forbidden = {"campaign_id", "causes", "fault_parameters", "oracle_action", "split"}
    assert forbidden.isdisjoint(FEATURE_NAMES)


def test_backend_lock_requires_cuda_when_present() -> None:
    path = Path("artifacts/manifests/lightgbm_backend_lock.json")
    if not path.exists():
        pytest.skip("backend lock not materialized")
    lock = load_json(path)
    assert lock["status"] == "PASS"
    assert lock.get("backend") == "cuda" or lock.get("device_type") == "cuda"
    assert lock.get("parameters", {}).get("gpu_device_id", lock.get("gpu_device_id")) == 0
    identity = lock.get("gpu_identity", {})
    assert identity.get("name") == "NVIDIA GeForce RTX 4090 Laptop GPU"


def test_criteo_profile_contract_when_present() -> None:
    path = Path("artifacts/anchors/criteo_profile.json")
    if not path.exists():
        pytest.skip("Criteo profile not materialized")
    profile = validate_completed_profile(path)
    required = {
        "rows",
        "expected_schema",
        "timestamp_min",
        "timestamp_max",
        "campaign_count",
        "unique_conversion_count",
        "missing_values",
        "categorical_fields",
        "archive_sha256",
        "source_member",
        "source_eof_reached",
        "completed_at_utc",
        "profiler_code_sha256",
        "config_sha256",
        "anchor_sha256",
    }
    assert required <= profile.keys()
    assert profile["rows"] == 16_468_027
    assert (
        profile["archive_sha256"]
        == "242acae50d9eadda739da1dab7c5fec6f4aee3e4e17b315e2c42c2d42f339d09"
    )
    assert profile["status"] == "COMPLETE"
    assert profile["successful_completion"] is True
    assert profile["partial"] is False


def test_cache_files_are_complete_json() -> None:
    cache = Path("artifacts/cache/llm_calls")
    for path in list(cache.glob("*.json"))[:100]:
        value = json.loads(path.read_text())
        assert {"text", "tokens", "latency_ms"} <= value.keys()


def test_e4_result_persists_latency_quantiles_for_router_lineage() -> None:
    path = Path("artifacts/experiments/E4/result.json")
    if not path.exists():
        pytest.skip("E4 result not materialized")
    result = json.loads(path.read_text())
    for candidate in ("B3", "B4"):
        metrics = result["metrics"][candidate]
        assert "p50_latency_ms" in metrics
        assert "p95_latency_ms" in metrics
