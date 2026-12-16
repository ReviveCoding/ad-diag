"""Engineering checks only. Never create phase outputs or access final splits."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import tempfile
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from typing import Any

import pandas as pd

from ad_diag.agents import runtime as b4
from ad_diag.simulator.core import generate_incidents, replay
from ad_diag.util import sha
from ad_diag_a2a.diagnostics import COORDINATOR, FrozenResponses, Observation
from ad_diag_a2a.transport import cluster, delegate


class EvidenceResponder:
    """Exercise the unchanged B4 evaluator with deterministic, non-LLM responses."""

    revision = "a2a-evidence-test-only"

    def __init__(self) -> None:
        self.runtime_identity: dict[str, Any] = {}

    def generate_batch(
        self, prompts: list[str], seed: int, max_tokens: int
    ) -> list[tuple[str, int, float]]:
        output = []
        for prompt in prompts:
            if max_tokens == 40:
                evidence, _ = json.JSONDecoder().raw_decode(prompt.split("Evidence=", 1)[1])
                causes = b4.supported_causes(evidence)
            elif max_tokens == 48:
                summary = json.loads(prompt.split(". Specialists=", 1)[1])
                causes = sorted({cause for item in summary for cause in item["causes"]})[:2]
            else:
                raise ValueError("unexpected B4 prompt")
            output.append((json.dumps({"causes": causes}), 0, 0.0))
        return output


# Fixed SHA-256 values from the original Git tree. A different research run
# requires explicit review, never auto-accept a locally regenerated manifest.
PINS = {
    "manifests/e4_run.json": "8b9e27448a030403274bbda3dcd6480ec08fb4c40799c9e62fcb42b63f4cf6e1",
    "manifests/e6_policy.json": "a4a8174b7d7476fdeb726d65d7206fcfce9de88525f1776d56faa032433a5d2a",
    "manifests/c5_router_lock.json": "c5e857bf93c95b088b416fa10690baae4744be064aa896b0f572e56b9ec7f306",
    "manifests/e5_input_manifest.json": "26d541ceb319aa0af4f1b1969cdccf3bdae70d602bb7e6a36edd8aa9ff876fca",
    "manifests/split_full_nonfinal.json": "1d9269c282e300e4a5b76e33873db3bae2871e6ed864c83415e9eced17d751fc",
}


def checked(root: Path, path: str, expected: str) -> Path:
    file = root / path
    if not file.is_file() or file.resolve() != file or sha(file) != expected:
        raise RuntimeError(f"missing or unverified research input: {path}")
    return file


def historical_inputs(
    root: Path,
) -> tuple[
    list[dict[str, Any]],
    FrozenResponses,
    dict[str, list[str]],
    dict[str, dict[str, Any]],
    dict[str, float],
]:
    """Validate the original non-final inputs and historical predictions before serving."""
    root = root.resolve()
    docs = {p: json.loads(checked(root, p, h).read_bytes()) for p, h in PINS.items()}
    run = docs["manifests/e4_run.json"]
    split = docs["manifests/split_full_nonfinal.json"]
    policy = docs["manifests/e6_policy.json"]
    lock = docs["manifests/c5_router_lock.json"]
    dataset = checked(root, "cache/incidents_full_nonfinal.json", split["sha256"])
    dev_file = checked(root, "experiments/E4/agent_outputs.parquet", run["output_sha256"])
    policy_file = checked(
        root, "experiments/E6/policy_agent_reliability.parquet", policy["output_sha256"]
    )
    hybrid_hash = next(
        entry["sha256"]
        for entry in docs["manifests/e5_input_manifest.json"]["inputs"]
        if entry["path"] == "artifacts/experiments/E5/policy_hybrid_outputs.parquet"
    )
    hybrid_file = checked(root, "experiments/E5/policy_hybrid_outputs.parquet", hybrid_hash)
    model = b4.CacheOnlyQwen(run["model_revision"], run["runtime_identity"])
    if (
        run["dataset_sha256"] != split["sha256"]
        or run["model_revision"] != policy["identity"]["model_revision"]
        or run["output_sha256"] != lock["e4_output_sha256"]
        or (root / "cache/llm_calls").resolve() != root / "cache/llm_calls"
        or not (root / "cache/llm_calls").is_dir()
    ):
        raise RuntimeError("missing response cache or inconsistent research lineage")
    rows = json.loads(dataset.read_bytes())
    if len(rows) != split["incidents"] or any(
        row["split"] not in split["authorized_splits"] for row in rows
    ):
        raise RuntimeError("unexpected non-final split")
    rows = [row for row in rows if row["split"] in ("dev", "policy")]
    dev = pd.read_parquet(dev_file)
    policy_b4 = pd.read_parquet(policy_file)
    stored = pd.concat([dev[dev["candidate"] == "B4"], policy_b4])
    predictions = stored.set_index("incident_id", verify_integrity=True)["predicted"].map(
        json.loads
    )
    hybrid = pd.read_parquet(hybrid_file).set_index("incident_id", verify_integrity=True)
    if (
        len(rows) != 1500
        or len(predictions) != 1500
        or len(hybrid) != 600
        or set(predictions.index) != {row["incident_id"] for row in rows}
        or set(hybrid.index) != {row["incident_id"] for row in rows if row["split"] == "policy"}
    ):
        raise RuntimeError("historical incident coverage mismatch")
    return (
        rows,
        FrozenResponses(root / "cache/llm_calls", model),
        predictions.to_dict(),
        hybrid.to_dict(orient="index"),
        lock["selected"],
    )


def check_policy(
    rows: list[dict[str, Any]],
    remote: list[dict[str, Any]],
    hybrid: dict[str, dict[str, Any]],
    selected: dict[str, float],
) -> dict[str, Any]:
    """Hold B2 decisions and routing fixed. Substitute only the routed B4 outputs."""
    exact = routed = critical = 0
    ratios = []
    for row, prediction in zip(rows, remote, strict=True):
        if row["split"] != "policy":
            continue
        stored = hybrid[row["incident_id"]]
        use_agent = bool(stored["routed_to_agent"])
        expected_route = (
            stored["b2_confidence"] < selected["tau_ml"]
            or stored["isolation_forest_ood"] > selected["gamma"]
            or stored["evidence_completeness"] < selected["c_min"]
        )
        original = json.loads(stored["predicted"])
        causes = sorted(prediction["causes"]) if use_agent else original
        if expected_route != use_agent or causes != original:
            raise RuntimeError("C5 route or diagnosis drift")
        outcome = replay(row, b4.diagnosis_from_causes(causes) or ["NO_ACTION"], "C5-policy")
        if not math.isclose(
            outcome["recovery_ratio"], stored["recovery_ratio"], rel_tol=0, abs_tol=1e-12
        ):
            raise RuntimeError("C5 recovery drift")
        routed += use_agent
        exact += set(causes) == set(row["causes"])
        critical += outcome["critical_wrong_action"]
        ratios.append(outcome["recovery_ratio"])
    n = len(ratios)
    if n != 600:
        raise RuntimeError("C5 historical coverage mismatch")
    metrics = {
        "exact_diagnosis_rate": exact / n,
        "agent_invocation_rate": routed / n,
        "recovery_ratio": math.fsum(ratios) / n,
        "critical_wrong_action_rate": critical / n,
    }
    if any(not math.isclose(v, selected[k], rel_tol=0, abs_tol=1e-12) for k, v in metrics.items()):
        raise RuntimeError("C5 historical metric mismatch")
    return {"policy_incidents": n, "routed": routed, **metrics}


def native(rows: list[dict[str, Any]], cache: FrozenResponses | None) -> list[dict[str, Any]]:
    if cache:
        return b4.evaluate_agents_batched(
            cache.model, rows, cache.root, batch_size=64, include_b3=False
        )
    with tempfile.TemporaryDirectory(prefix="ad-diag-a2a-") as tmp:
        return b4.evaluate_agents_batched(
            EvidenceResponder(), rows, Path(tmp), batch_size=64, include_b3=False
        )


async def verify(profile: str, artifacts: Path) -> dict[str, Any]:
    cache = None
    if profile == "historical":
        rows, cache, predictions, hybrid, selected = historical_inputs(artifacts)
    elif profile in ("smoke", "full"):
        rows = generate_incidents(profile, roles=("dev", "policy"))
    else:
        raise ValueError("unknown protocol check")
    expected = native(rows, cache)
    counts: Counter[str] = Counter()
    ids: set[str] = set()
    remote: list[dict[str, Any]] = []
    async with cluster(cache) as (urls, clients):
        for start in range(0, len(rows), 8):
            batch = rows[start : start + 8]
            results = await asyncio.gather(
                *(
                    delegate(clients[COORDINATOR], COORDINATOR, Observation.from_row(row))
                    for row in batch
                )
            )
            for row, (parent_id, answer) in zip(batch, results, strict=True):
                ref = expected[len(remote)]
                traces = [{"scope": s["scope"], "causes": s["causes"]} for s in ref["traces"][:-1]]
                if (
                    answer["incident_id"] != ref["incident_id"]
                    or answer["specialists"] != traces
                    or answer["causes"] != ref["causes"]
                    or answer["actions"] != ref["actions"]
                    or len(answer["child_task_ids"]) != len(traces)
                    or replay(row, answer["actions"], "B4") != replay(row, ref["actions"], "B4")
                ):
                    raise RuntimeError(f"B4 parity failed for {row['incident_id']}")
                if cache and sorted(answer["causes"]) != predictions[row["incident_id"]]:
                    raise RuntimeError(f"historical B4 drift for {row['incident_id']}")
                counts.update(s["scope"] for s in traces)
                for task_id in [parent_id, *answer.pop("child_task_ids")]:
                    if not task_id or task_id in ids:
                        raise RuntimeError("missing or duplicate A2A task ID")
                    ids.add(task_id)
                remote.append(answer)
    if not rows or len(remote) != len(expected) or len(counts) != 4:
        raise RuntimeError("insufficient task coverage")
    report: dict[str, Any] = {
        "profile": profile,
        "sdk": version("a2a-sdk"),
        "protocol": "A2A 1.0 / JSON-RPC / loopback HTTP",
        "backend": "qwen-cache" if cache else "deterministic evidence rules",
        "agent_cards": sorted(urls),
        "incidents": dict(Counter(row["split"] for row in rows)),
        "specialist_tasks": dict(counts),
        "completed_tasks_read_back": len(ids),
        "matching_b4_outputs": len(remote),
        "outputs_sha256": hashlib.sha256(json.dumps(remote, sort_keys=True).encode()).hexdigest(),
        "historical_c5": check_policy(rows, remote, hybrid, selected) if cache else "NOT RUN",
        "new_qwen_inference": False,
        "status": "PASS",
    }
    return report
