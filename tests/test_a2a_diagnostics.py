"""Exercise the SDK across loopback sockets, never a model or a research run."""

from __future__ import annotations

import asyncio
import json
import threading
from pathlib import Path

import pytest

pytest.importorskip("a2a.server.routes")

import httpx
from a2a import types as a2a
from a2a.utils.errors import TaskNotFoundError

from ad_diag.agents import runtime as b4
from ad_diag.simulator.core import generate_incidents, replay
from ad_diag_a2a.diagnostics import COORDINATOR, SCOPES, FrozenResponses, Observation, reconcile
from ad_diag_a2a.transport import cluster, delegate, discover, message, serve
from ad_diag_a2a.verification import (
    PINS,
    EvidenceResponder,
    check_policy,
    historical_inputs,
    native,
    verify,
)


def sample():
    return generate_incidents("smoke", roles=("dev",))[0]


def test_wire_smoke_matches_unchanged_b4(tmp_path):
    report = asyncio.run(verify("smoke", tmp_path))
    assert report["status"] == "PASS"
    assert report["incidents"] == {"dev": 60, "policy": 40}
    assert report["matching_b4_outputs"] == 100
    assert set(report["agent_cards"]) == {*SCOPES, COORDINATOR}
    assert set(report["specialist_tasks"]) == set(SCOPES)
    assert report["completed_tasks_read_back"] == 100 + sum(report["specialist_tasks"].values())
    assert report["historical_c5"] == "NOT RUN"
    assert not report["new_qwen_inference"]
    assert not list(tmp_path.iterdir())


def test_rejected_requests_and_independent_task_stores():
    async def exercise():
        obs = Observation.from_row(sample())
        async with cluster() as (urls, clients):
            assert len(set(urls.values())) == 5
            assert all(url.startswith("http://127.0.0.1:") for url in urls.values())
            caller = clients[COORDINATOR]
            task_id, answer = await delegate(caller, COORDINATOR, obs)
            assert answer["child_task_ids"]
            with pytest.raises(TaskNotFoundError):
                await clients["pacing"].get_task(a2a.GetTaskRequest(id=task_id))
            for role, payload in [
                (COORDINATOR, {**obs.model_dump(), "causes": ["label"]}),
                (COORDINATOR, {**obs.model_dump(), "incident_id": "final_iid-0000"}),
                (COORDINATOR, {**obs.model_dump(), "seed": "4294967296"}),
                (COORDINATOR, {**obs.model_dump(), "features": {}}),
                ("auction", obs.model_dump()),
            ]:
                events = [e async for e in clients[role].send_message(message(payload))]
                assert events[0].task.status.state == a2a.TaskState.TASK_STATE_REJECTED
                assert not events[0].task.artifacts
            async with httpx.AsyncClient(trust_env=False) as http:
                with pytest.raises(RuntimeError, match="Agent Card"):
                    await discover(http, urls["pacing"], "deal")

    asyncio.run(exercise())


def test_cancel_inflight_task():
    async def exercise():
        started, stopped = asyncio.Event(), asyncio.Event()

        async def slow(obs):
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                stopped.set()

        async with serve("pacing", slow) as url, httpx.AsyncClient(trust_env=False) as http:
            client = await discover(http, url, "pacing")
            request = message(Observation.from_row(sample()).scoped("pacing").model_dump())
            request.configuration.return_immediately = True
            events = [event async for event in client.send_message(request)]
            await asyncio.wait_for(started.wait(), 3)
            task_id = events[0].task.id
            task = await client.cancel_task(a2a.CancelTaskRequest(id=task_id))
            assert task.status.state == a2a.TaskState.TASK_STATE_CANCELED
            await asyncio.wait_for(stopped.wait(), 3)
            saved = await client.get_task(a2a.GetTaskRequest(id=task_id))
            assert saved.status.state == task.status.state
            assert not saved.artifacts

    asyncio.run(exercise())


def test_scope_boundaries_and_unsupported_specialist_results():
    row = sample()
    with pytest.raises(ValueError, match="dev or policy"):
        Observation.from_row({**row, "split": "final_ood"})
    obs = Observation.from_row(row)
    assert set(obs.model_dump()) == {"incident_id", "seed", "features"}
    assert set(obs.scoped("deal").features) == set(b4.incident_evidence(row, "deal"))
    with pytest.raises(ValueError):
        reconcile(obs, [], None)
    for role, identifier, causes in [
        ("deal", obs.incident_id, []),
        ("pacing", "policy-0000", []),
        ("pacing", obs.incident_id, ["unsupported"]),
    ]:
        with pytest.raises(ValueError, match="unsupported"):
            reconcile(obs, [{"scope": role, "incident_id": identifier, "causes": causes}], None)


class FixtureResponder(EvidenceResponder):
    """Write a temporary native cache with abstentions and unsupported answers."""

    revision = "test-fixture-only"

    def generate_batch(self, prompts, seed, max_tokens):
        outputs = super().generate_batch(prompts, seed, max_tokens)
        return [
            ('{"causes":[]}', 0, 0.0)
            if max_tokens == 48 or "auction specialist" in prompt
            else result
            for prompt, result in zip(prompts, outputs, strict=True)
        ]


def test_cache_identity_and_orchestrator_fallback(tmp_path, monkeypatch):
    rows = generate_incidents("smoke", roles=("dev",))[:3]
    for row, value in zip(rows, [1.0, 0.0, 0.49999], strict=True):
        row["features"] = dict.fromkeys(row["features"], value)
    model = FixtureResponder()
    expected = b4.evaluate_agents_batched(model, rows, tmp_path, batch_size=8, include_b3=False)
    run = json.loads((Path(__file__).parents[1] / "artifacts/manifests/e4_run.json").read_text())
    identity = {**run["runtime_identity"], "model_revision": model.revision}
    cache = FrozenResponses(tmp_path, b4.CacheOnlyQwen(model.revision, identity))
    loop_thread = threading.get_ident()
    resolve = FrozenResponses.resolve

    def check_worker(*args):
        # Even a slow filesystem must not monopolize the HTTP event loop.
        assert threading.get_ident() != loop_thread
        return resolve(*args)

    monkeypatch.setattr(FrozenResponses, "resolve", check_worker)
    original = {f: f.read_bytes() for f in tmp_path.iterdir()}
    assert all(t["cache_hit"] for result in native(rows, cache) for t in result["traces"])

    async def exercise():
        async with cluster(cache) as (_, clients):
            for row, ref in zip(rows, expected, strict=True):
                _, answer = await delegate(
                    clients[COORDINATOR], COORDINATOR, Observation.from_row(row)
                )
                assert answer["causes"] == ref["causes"]
                assert answer["actions"] == ref["actions"]
                assert answer["specialists"] == [
                    {"scope": t["scope"], "causes": t["causes"]} for t in ref["traces"][:-1]
                ]
            assert len(expected[0]["traces"]) == 5
            assert expected[0]["traces"][1]["causes"] == []
            assert len(expected[1]["traces"]) == 1
            assert {f: f.read_bytes() for f in tmp_path.iterdir()} == original
            file = next(f for f in original if b"B4-specialist:pacing" in original[f])
            entry = json.loads(original[file])
            entry["identity"]["role"] = "invalid"
            file.write_text(json.dumps(entry))
            with pytest.raises(RuntimeError, match="cache miss"):
                native(rows, cache)
            client = clients[COORDINATOR]
            obs = next(
                Observation.from_row(r)
                for r in rows
                if r["incident_id"] == entry["identity"]["incident_id"]
            )
            with pytest.raises(RuntimeError, match="TASK_STATE_FAILED"):
                await delegate(client, COORDINATOR, obs)
            assert json.loads(file.read_text()) == entry
            file.unlink()
            with pytest.raises(RuntimeError, match="TASK_STATE_FAILED"):
                await delegate(client, COORDINATOR, obs)
            assert not file.exists()

    asyncio.run(exercise())


def test_historical_inputs_require_pinned_artifacts(tmp_path):
    root = Path(__file__).parents[1] / "artifacts"
    (tmp_path / "manifests").mkdir()
    for path in PINS:
        (tmp_path / path).write_bytes((root / path).read_bytes())
    with pytest.raises(RuntimeError, match="incidents_full_nonfinal"):
        historical_inputs(tmp_path)
    (tmp_path / "manifests/e4_run.json").write_text("{}")
    with pytest.raises(RuntimeError, match="e4_run"):
        historical_inputs(tmp_path)
    assert not (tmp_path / "cache").exists()


def test_c5_replay_rejects_route_prediction_and_recovery_drift():
    # Independent synthetic fixture: perfect labels, half routed. No published results used.
    rows = generate_incidents("full", roles=("policy",))
    selected = {
        "tau_ml": 0.5,
        "gamma": 0.9,
        "c_min": 0.4,
        "exact_diagnosis_rate": 1.0,
        "agent_invocation_rate": 0.5,
        "critical_wrong_action_rate": 0.0,
        "recovery_ratio": 0.92,
    }
    remote, hybrid = [], {}
    for i, row in enumerate(rows):
        routed = i % 2 == 0
        remote.append({"causes": row["causes"] if routed else []})
        hybrid[row["incident_id"]] = {
            "predicted": json.dumps(sorted(row["causes"])),
            "routed_to_agent": routed,
            "b2_confidence": 0.1 if routed else 0.8,
            "isolation_forest_ood": 0,
            "evidence_completeness": 1,
            "recovery_ratio": replay(row, row["oracle_action"], "C5-policy")["recovery_ratio"],
        }
    assert check_policy(rows, remote, hybrid, selected)["routed"] == 300
    first = hybrid[rows[0]["incident_id"]]
    for key, wrong in [("routed_to_agent", False), ("predicted", "[]"), ("recovery_ratio", 0)]:
        previous, first[key] = first[key], wrong
        with pytest.raises(RuntimeError, match="drift"):
            check_policy(rows, remote, hybrid, selected)
        first[key] = previous


def test_standard_jsonrpc_without_sdk_client():
    """An independent HTTP caller can discover, delegate and retrieve the result."""

    async def exercise():
        async with (
            cluster() as (urls, _),
            httpx.AsyncClient(trust_env=False, headers={"A2A-Version": "1.0"}) as http,
        ):
            url = urls[COORDINATOR]
            card = (await http.get(url + ".well-known/agent-card.json")).raise_for_status().json()
            assert card["supportedInterfaces"] == [
                {"url": url, "protocolBinding": "JSONRPC", "protocolVersion": "1.0"}
            ]
            obs = Observation.from_row(sample())
            part = {"mediaType": "application/json", "data": obs.model_dump()}
            payload = {"messageId": "wire-test", "role": "ROLE_USER", "parts": [part]}
            req = {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "SendMessage",
                "params": {"message": payload},
            }
            sent = (await http.post(url, json=req)).raise_for_status().json()
            task = sent["result"]["task"]
            assert task["status"]["state"] == "TASK_STATE_COMPLETED"
            assert sent["id"] == 1
            req = {"jsonrpc": "2.0", "id": 2, "method": "GetTask", "params": {"id": task["id"]}}
            got = (await http.post(url, json=req)).raise_for_status().json()
            assert got["id"] == 2
            assert got["result"]["artifacts"] == task["artifacts"]
            result = task["artifacts"][0]["parts"][0]["data"]
            assert result["actions"] == ["ESCALATE_BUDGET"]
            assert len(result["child_task_ids"]) == 1
            req["params"] = {"id": result["child_task_ids"][0]}
            child = (await http.post(urls["pacing"], json=req)).raise_for_status().json()["result"]
            evidence = child["history"][0]["parts"][0]["data"]
            assert evidence == obs.scoped("pacing").model_dump()
            assert child["artifacts"][0]["parts"][0]["data"]["causes"] == ["BUDGET_EXHAUSTION"]

    asyncio.run(exercise())
