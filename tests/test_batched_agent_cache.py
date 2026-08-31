from pathlib import Path

from ad_diag.agents.runtime import _request, _resolve_batched
from ad_diag.util import atomic_json


class DummyModel:
    def __init__(self) -> None:
        self.calls = 0

    def generate_batch(self, prompts: list[str], seed: int, max_tokens: int):
        self.calls += 1
        return [('{"causes":[]}', 3, 1.0) for _ in prompts]


def request(key: str) -> dict[str, object]:
    return _request("revision", key, {"value": key}, key, "test", 1, 8)


def test_batched_cache_resume_skips_completed_calls(tmp_path: Path) -> None:
    done = request("done")
    atomic_json(
        tmp_path / f"{done['key']}.json",
        {"identity": done["identity"], "text": "cached", "tokens": 1, "latency_ms": 0.1},
    )
    model = DummyModel()
    results = _resolve_batched(model, [request("done"), request("new")], tmp_path, batch_size=8)
    assert model.calls == 1
    assert results[0]["cache_hit"] is True
    assert results[1]["cache_hit"] is False
    assert (tmp_path / f"{request('new')['key']}.json").exists()


def test_all_cache_hits_perform_no_inference(tmp_path: Path) -> None:
    done = request("done")
    atomic_json(
        tmp_path / f"{done['key']}.json",
        {"identity": done["identity"], "text": "cached", "tokens": 1, "latency_ms": 0.1},
    )
    model = DummyModel()
    results = _resolve_batched(model, [request("done")], tmp_path, batch_size=8)
    assert model.calls == 0
    assert results[0]["cache_hit"] is True


def test_stale_cache_identity_is_rejected(tmp_path: Path) -> None:
    current = request("same")
    path = tmp_path / f"{current['key']}.json"
    atomic_json(path, {"text": "stale", "tokens": 1, "latency_ms": 0.1})
    model = DummyModel()
    results = _resolve_batched(model, [current], tmp_path, batch_size=8)
    assert model.calls == 1
    assert results[0]["cache_hit"] is False
    assert results[0]["identity"] == current["identity"]
