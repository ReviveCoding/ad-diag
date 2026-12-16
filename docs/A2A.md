# AD-DIAG over A2A

This optional package runs the B4 delegation pattern over [A2A 1.0](https://a2a-protocol.org/latest/specification/) using the [official Python SDK](https://github.com/a2aproject/a2a-python/releases/tag/v1.4.1). One orchestrator and four specialists run in a single process on five separate IPv4 loopback ports. Each has an Agent Card, a JSON-RPC endpoint and its own in-memory task store. Requests between services cross actual HTTP sockets.

## Run the checks

Use a separate environment from the frozen CUDA research environment. From the repository root on Linux or WSL2, run

```bash
python3 -m venv .venv-a2a
source .venv-a2a/bin/activate
python -m pip install --upgrade pip
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.7.1+cpu'
python -m pip install -e '.[a2a]' 'pytest>=8.3'
python -m pytest -q tests/test_a2a_diagnostics.py
python -m ad_diag_a2a smoke
python -m ad_diag_a2a full
```

These commands use CPU packages for imports and protocol tests. They download no model weights and run no experiment phases. The transport command named `full` is separate from the scientific pipeline. It generates only synthetic dev and policy observations, with no data anchors. Neither command reads the research cache. Native B4 writes its test responses into a temporary directory.

## Inspect the services

Run `python -m ad_diag_a2a serve --port 8787` for a local, deterministic demo. The process prints all five URLs. Use Ctrl+C to stop it. From another terminal in the same environment, run

```bash
curl -fsS http://127.0.0.1:8787/.well-known/agent-card.json
python - <<'PY'
import asyncio
import httpx
from ad_diag.simulator.core import generate_incidents
from ad_diag_a2a.diagnostics import COORDINATOR, Observation
from ad_diag_a2a.transport import delegate, discover

async def example():
    row = generate_incidents("smoke", roles=("dev",))[0]
    async with httpx.AsyncClient(trust_env=False) as http:
        client = await discover(http, "http://127.0.0.1:8787/", COORDINATOR)
        task_id, result = await delegate(client, COORDINATOR, Observation.from_row(row))
        print(task_id, result)

asyncio.run(example())
PY
```

Each user message contains one JSON data part with an incident ID, a decimal seed string and a finite feature map. The coordinator accepts only the union of B4's scoped fields. It sends each specialist just its own evidence, rounded as in B4. Labels, actions and simulation outcomes stay outside the request. Only roles with a supported cause receive work. Responses are reconciled in fixed scope order, even when parallel requests finish in a different order.

The client checks the role, URL, binding and version before sending a message. It verifies the terminal state, context, artifact and incident against a separate GetTask call. The parent artifact links to child task IDs in specialist order. Invalid observations are rejected. Failed children and cache misses fail the diagnosis. The scope filters also reject unsupported causes from a child. The tests include a plain HTTP JSON-RPC caller, task cancellation, isolated task stores and corrupted cache entries.

The demo has no authentication, durable storage or retention limits. Use only trusted, finite local workloads. Stop the process to clear all tasks. It advertises neither streaming nor push notifications.

## Differential check

The unmodified native B4 evaluator receives deterministic responses derived from its prompts. The A2A services compute the same rule from their structured observations. For every incident, the verifier compares ordered specialist decisions, causes, actions and simulator replay. It also requires distinct task IDs and all four specialist roles. A mismatch exits with a nonzero status.

Two full runs with Python 3.12, NumPy 2.3.5 then 2.2.6 and a2a-sdk 1.4.1 produced the same normalized output digest. Random task IDs are removed before hashing.

| Check | Observed |
| --- | ---: |
| Synthetic dev / policy | 900 / 600 |
| Matching B4 results | 1,500 / 1,500 |
| Pacing / auction / supply / deal tasks | 418 / 418 / 410 / 398 |
| Completed tasks retrieved, including 1,500 parents | 3,144 |
| New Qwen generations | 0 |

SHA-256 of ordered outputs is `8e6852045a5eb9b9aeeca1fb436bc689cdf32f858f436f3d4b6b25793b62fa2c`.

Agreement measures transport fidelity under fixed decisions. It supplies no new diagnosis accuracy, recovery, latency or production-scale claim.

## Read-only historical replay

To compare the original Qwen responses and the frozen hybrid policy, point the command at the original artifacts directory.

```bash
python -m ad_diag_a2a historical --artifacts /path/to/original/artifacts
```

This mode requires the following original inputs, including files intentionally omitted from Git.

- The five manifests pinned in [verification.py](../src/ad_diag_a2a/verification.py) from base commit `78219a762ba63f3ad20f7bae7343401488bc93d5`.
- `cache/incidents_full_nonfinal.json` and the identity-bound B4 responses in `cache/llm_calls/`.
- `experiments/E4/agent_outputs.parquet`, `experiments/E6/policy_agent_reliability.parquet` and `experiments/E5/policy_hybrid_outputs.parquet`.

The verifier checks the manifest, dataset and prediction file hashes. Each cached response must match the native request identity, including model revision, prompt and evidence hashes, scope, seed and generation settings. Missing inputs stop the command. It never regenerates a missing record, trains a model or writes phase outputs.

All 900 dev and 600 policy B4 results must match the stored predictions. For C5, the verifier checks each saved route against the frozen thresholds, keeps the stored B2 results for non-routed cases and substitutes A2A results only for routed cases. It checks the original diagnoses and each simulated recovery, then compares the four aggregate metrics with the [C5 policy lock](../artifacts/manifests/c5_router_lock.json). This preserves the distinction between the 900-case E4 development set and the 600-case C5 policy set.

Historical verification requires original local files. The deterministic checks explicitly report `historical_c5: NOT RUN`. A cache replay would validate stored decisions, with no fresh Qwen inference. The [existing terminal audit](../artifacts/manifests/e0_e9_terminal_audit.json), E1 failure and preflight hold remain unchanged. No command accesses E10 or E11.
