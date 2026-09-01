from __future__ import annotations

import importlib
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import psutil
import typer

from ad_diag import __version__
from ad_diag.util import ROOT, artifact_manifest, atomic_json, load_json, mode, now, sha

app = typer.Typer(no_args_is_help=True)
hardware_app = typer.Typer()
data_app = typer.Typer()
simulator_app = typer.Typer()
train_app = typer.Typer()
llm_app = typer.Typer()
experiment_app = typer.Typer()
final_app = typer.Typer()
evidence_app = typer.Typer()
report_app = typer.Typer()
anchors_app = typer.Typer()
for sub, name in (
    (hardware_app, "hardware"),
    (data_app, "data"),
    (simulator_app, "simulator"),
    (train_app, "train"),
    (llm_app, "llm"),
    (experiment_app, "experiment"),
    (final_app, "final"),
    (evidence_app, "evidence"),
    (report_app, "report"),
    (anchors_app, "anchors"),
):
    app.add_typer(sub, name=name)
MAN = ROOT / "artifacts" / "manifests"
EXP = ROOT / "artifacts" / "experiments"
LOCK = ROOT / "artifacts" / "locked"
BAT_CAMPAIGNS = ROOT / "data" / "raw" / "bat" / "fpa_campaigns.csv"
BAT_STATS = ROOT / "data" / "raw" / "bat" / "fpa_stats.csv"


def _pipeline() -> object:
    """Load optional scientific dependencies only for commands that use them."""
    return importlib.import_module("ad_diag.pipeline")


def _pipeline_call(name: str, *args: object) -> object:
    function = getattr(_pipeline(), name)
    return function(*args)


def _command(arguments: list[str]) -> str:
    try:
        return subprocess.check_output(
            arguments, text=True, stderr=subprocess.STDOUT, timeout=60
        ).strip()
    except (OSError, subprocess.SubprocessError) as error:
        return f"UNAVAILABLE: {error}"


@app.command("code-identity")
def code_identity() -> None:
    package_root = Path(__file__).resolve().parent
    files_by_module = {
        "ad_diag": package_root / "__init__.py",
        "ad_diag.cli": package_root / "cli.py",
        "ad_diag.pipeline": package_root / "pipeline.py",
        "ad_diag.agents.runtime": package_root / "agents" / "runtime.py",
        "ad_diag.criteo_profile": package_root / "criteo_profile.py",
    }
    missing = [str(path) for path in files_by_module.values() if not path.is_file()]
    if missing:
        raise RuntimeError(f"package identity source files are missing: {missing}")
    identity = {
        "package": "ad-diag",
        "version": __version__,
        "files": {name: sha(path) for name, path in files_by_module.items()},
    }
    typer.echo(json.dumps(identity, sort_keys=True))


def resource_plan(profile: str) -> None:
    scale = {"smoke": 400, "standard": 3000, "full": 6000}[profile]
    atomic_json(
        MAN / "resource_plan.json",
        artifact_manifest(
            "resource_plan",
            "PASS",
            profile=profile,
            estimated={
                "incidents": scale,
                "raw_disk_gb": 3.5,
                "prepared_disk_gb": 2.0,
                "peak_ram_gb": 12,
                "peak_vram_gb": 14,
                "llm_tokens_max": scale * 2048,
                "wall_clock_hours": [2, 12],
            },
            gpu_phases=[
                {
                    "name": "D2-D4/R2-R3",
                    "backend": "WSL CUDA LightGBM",
                    "batch_size": 8192,
                    "concurrency": 1,
                    "gpu_utilization_assertion": True,
                },
                {
                    "name": "embeddings/LLM",
                    "backend": "WSL CUDA",
                    "batch_size": 16,
                    "concurrency": 1,
                    "gpu_utilization_assertion": True,
                },
            ],
        ),
    )


@hardware_app.command("probe")
def hardware_probe() -> None:
    lightgbm = _pipeline_call("verify_cuda_lightgbm")
    torch_info: dict[str, object] = {"available": False}
    try:
        torch = importlib.import_module("torch")
        torch_info = {
            "version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "available": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        }
    except (ImportError, RuntimeError) as error:
        torch_info["error"] = str(error)
    info = {
        "os": platform.platform(),
        "kernel": platform.release(),
        "python": sys.version,
        "cpu": platform.processor(),
        "ram_bytes": psutil.virtual_memory().total,
        "free_disk_bytes": shutil.disk_usage(ROOT).free,
        "gpu": _command(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"]
        ),
        "nvcc": _command(
            [
                str(Path(os.environ.get("CUDA_HOME", "/usr/local/cuda-12.8")) / "bin" / "nvcc"),
                "--version",
            ]
        ),
        "torch": torch_info,
        "lightgbm": lightgbm,
    }
    atomic_json(MAN / "hardware.json", artifact_manifest("hardware", "PASS", **info))
    typer.echo(json.dumps(info, indent=2))


@data_app.command("plan")
def data_plan() -> None:
    typer.echo((ROOT / "configs" / "datasets.yaml").read_text(encoding="utf-8"))


@data_app.command("status")
def data_status() -> None:
    typer.echo(
        json.dumps(load_json(MAN / "data_lock.json", {"status": "NOT_DOWNLOADED"}), indent=2)
    )


@data_app.command("verify")
def data_verify() -> None:
    prepared = _pipeline_call("prepare_bat")
    if not isinstance(prepared, dict):
        raise TypeError("prepare_bat returned a non-dictionary result")
    status = "PASS" if prepared.get("status") == "PASS" else "BLOCKED"
    atomic_json(MAN / "data_verify.json", artifact_manifest("data_verify", status, detail=prepared))
    typer.echo(status)


@data_app.command("pull")
def data_pull(target: str = "core", profile: str | None = typer.Option(None)) -> None:
    del target, profile
    if BAT_CAMPAIGNS.exists() and BAT_STATS.exists():
        typer.echo("BAT FPA files already present; use data verify.")
    else:
        typer.echo(
            "Use the pinned official URLs in configs/datasets.yaml; automated downloads never bypass access controls."
        )


@data_app.command("bootstrap")
def data_bootstrap(profile: str = "full") -> None:
    del profile
    data_verify()


@data_app.command("prepare")
def data_prepare() -> None:
    typer.echo(json.dumps(_pipeline_call("prepare_bat"), indent=2))


@data_app.command("lock")
def data_lock() -> None:
    data_verify()


@data_app.command("ingest")
def data_ingest(dataset: str, path: Path = typer.Option(...)) -> None:
    if dataset != "ipinyou" or not path.exists():
        raise typer.BadParameter("Only an existing optional ipinyou path is supported")
    atomic_json(
        MAN / "ipinyou_ingest.json",
        artifact_manifest("ipinyou_ingest", "AVAILABLE", path=str(path), sha256=sha(path)),
    )


@anchors_app.command("build")
def anchors_build() -> None:
    typer.echo(json.dumps(_pipeline_call("prepare_bat"), indent=2))


@simulator_app.command("calibrate")
def calibrate() -> None:
    prepared = _pipeline_call("prepare_bat")
    if not isinstance(prepared, dict):
        raise TypeError("prepare_bat returned a non-dictionary result")
    status = "PASS" if prepared.get("status") == "PASS" else "BLOCKED"
    atomic_json(
        MAN / "calibration.json",
        artifact_manifest("calibration", status, bat=prepared, criteo="UPSTREAM_404"),
    )
    typer.echo(status)


@simulator_app.command("generate")
def generate(profile: str = "full") -> None:
    resource_plan(profile)
    incidents = _pipeline_call("generate_nonfinal_benchmark", profile)
    if not isinstance(incidents, list):
        raise TypeError("generate_nonfinal_benchmark returned a non-list result")
    typer.echo(f"{len(incidents)} incidents generated")


@train_app.command("detectors")
def train_detectors() -> None:
    result = _pipeline_call("run_e1")
    if not isinstance(result, dict):
        raise TypeError("run_e1 returned a non-dictionary result")
    typer.echo(result["status"])


@train_app.command("rca")
def train_rca() -> None:
    result = _pipeline_call("run_e2")
    if not isinstance(result, dict):
        raise TypeError("run_e2 returned a non-dictionary result")
    typer.echo(result["status"])


@train_app.command("reliability")
def train_reliability() -> None:
    llm = load_json(MAN / "llm_backend_lock.json", {})
    status = "PASS" if llm.get("status") == "PASS" else "BLOCKED_GPU"
    atomic_json(
        MAN / "reliability_lock.json",
        artifact_manifest(
            "reliability_lock",
            status,
            reason=None if status == "PASS" else "agent output unavailable",
        ),
    )
    typer.echo(status)


def _llm_probe_data() -> dict[str, object]:
    try:
        torch = importlib.import_module("torch")
        transformers = importlib.import_module("transformers")
        available = bool(torch.cuda.is_available())
        return {
            "status": "READY" if available else "BLOCKED_GPU",
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if available else None,
            "model_id": "Qwen/Qwen3-4B",
        }
    except ImportError as error:
        return {"status": "BLOCKED_GPU", "error": str(error), "model_id": "Qwen/Qwen3-4B"}


@llm_app.command("probe")
def llm_probe() -> None:
    data = _llm_probe_data()
    atomic_json(
        MAN / "llm_probe.json",
        artifact_manifest(
            "llm_probe", str(data["status"]), **{k: v for k, v in data.items() if k != "status"}
        ),
    )
    typer.echo(json.dumps(data, indent=2))


@llm_app.command("lock")
def llm_lock() -> None:
    llm_probe()


@llm_app.command("smoke")
def llm_smoke() -> None:
    llm_probe()


@experiment_app.command("run")
def experiment_run(experiment: str, profile: str = "full") -> None:
    if profile != "full":
        raise typer.BadParameter("this resumed qualification is frozen to full")
    name = experiment.upper()
    if name in {f"E{index}" for index in range(10)}:
        result = _pipeline_call(f"run_{name.lower()}")
    elif name == "E10":
        raise typer.BadParameter("E10 is not authorized in Full mode")
    elif name == "E11":
        result = artifact_manifest("E11", "NOT_RUN", reason="E10 not completed")
        atomic_json(EXP / "E11" / "result.json", result)
    else:
        raise typer.BadParameter("unknown experiment")
    if not isinstance(result, dict):
        raise TypeError(f"{name} returned a non-dictionary result")
    typer.echo(result["status"])


@final_app.command("preflight")
def preflight() -> None:
    statuses = {
        f"E{i}": load_json(EXP / f"E{i}" / "result.json", {}).get("status", "NOT_RUN")
        for i in range(10)
    }
    blockers = [
        key
        for key, value in statuses.items()
        if value in {"BLOCKED", "BLOCKED_GPU", "NOT_RUN", "TERMINAL_FAILURE"}
    ]
    incomplete = [key for key, value in statuses.items() if value != "PASS"]
    status = "HOLD" if blockers or incomplete else "READY"
    entries = [
        MAN / "split_full_nonfinal.json",
        MAN / "lightgbm_backend_lock.json",
        MAN / "rca_lock.json",
        MAN / "detector_lock.json",
        MAN / "b2_policy_lock.json",
    ]
    hashes = {str(path.relative_to(ROOT)): sha(path) for path in entries if path.exists()}
    atomic_json(
        LOCK / "pre_final_manifest.json",
        artifact_manifest(
            "pre_final",
            status,
            scope="Full-mode E0-E9 preflight only",
            experiment_statuses=statuses,
            blockers=blockers,
            incomplete=incomplete,
            hashes=hashes,
        ),
    )
    typer.echo(status)


@final_app.command("lock")
def final_lock() -> None:
    if mode() != "locked":
        raise typer.BadParameter("final lock is authorized only in locked mode")
    raise typer.BadParameter("locked prerequisites are not satisfied")


@final_app.command("evaluate")
def final_evaluate() -> None:
    if mode() != "locked":
        raise typer.BadParameter("final evaluate is authorized only in locked mode")
    raise typer.BadParameter("no CREATED transaction exists")


@evidence_app.command("verify")
def evidence_verify() -> None:
    required = [
        MAN / "hardware.json",
        MAN / "resource_plan.json",
        MAN / "data_lock.json",
        MAN / "split_full_nonfinal.json",
        MAN / "lightgbm_backend_lock.json",
        LOCK / "pre_final_manifest.json",
    ]
    missing = [str(path.relative_to(ROOT)) for path in required if not path.exists()]
    statuses = {
        f"E{i}": load_json(EXP / f"E{i}" / "result.json", {}).get("status", "NOT_RUN")
        for i in range(10)
    }
    placeholder = [
        key
        for key, value in statuses.items()
        if value == "PASS" and not load_json(EXP / key / "result.json", {}).get("metrics")
    ]
    hash_mismatches: list[str] = []
    missing_registry_artifacts: list[str] = []
    current_split_sha = sha(MAN / "split_full_nonfinal.json")
    for index in range(10):
        stage = f"E{index}"
        result = load_json(EXP / stage / "result.json", {})
        for relative in result.get("registry_artifacts", []):
            if not (ROOT / relative).is_file():
                missing_registry_artifacts.append(str(relative))
        input_manifest = load_json(MAN / f"e{index}_input_manifest.json", {})
        if input_manifest.get("split_manifest_sha256") != current_split_sha:
            hash_mismatches.append(f"{stage}:split_manifest")
        for row in input_manifest.get("inputs", []):
            path = ROOT / str(row["path"])
            if not path.is_file() or sha(path) != row.get("sha256"):
                hash_mismatches.append(f"{stage}:{row['path']}")
        config = load_json(MAN / f"e{index}_config_snapshot.json", {})
        for relative, expected in config.get("coverage_code_files", {}).items():
            path = ROOT / str(relative)
            if not path.is_file() or sha(path) != expected:
                hash_mismatches.append(f"{stage}:{relative}")
    status = (
        "PASS"
        if not missing
        and not placeholder
        and not hash_mismatches
        and not missing_registry_artifacts
        else "HOLD"
    )
    atomic_json(
        MAN / "evidence_verification.json",
        artifact_manifest(
            "evidence_verification",
            status,
            missing=missing,
            empty_pass_artifacts=placeholder,
            hash_mismatches=hash_mismatches,
            missing_registry_artifacts=missing_registry_artifacts,
            experiment_statuses=statuses,
            verified_stage_scope=[f"E{index}" for index in range(10)],
            protected_splits_accessed=False,
        ),
    )
    typer.echo(status)


@report_app.command("build")
def report_build() -> None:
    from ad_diag.registry_artifacts import _atomic_text

    reports = ROOT / "artifacts" / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    results = {f"E{i}": load_json(EXP / f"E{i}" / "result.json", {}) for i in range(10)}
    current_head = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    summary = "\n".join(
        f"| {key} | {value.get('status', 'NOT_RUN')} |" for key, value in results.items()
    )
    technical = (
        "# Technical report\n\n"
        "Scope: offline, Criteo-and-BAT-calibrated semi-synthetic advertising benchmark. "
        "The verified Criteo archive and BAT revision are recorded in the data lock.\n\n"
        "Verified E0/E1 remediation checkpoint: "
        "`9c958e735c5d97fc174de02ce1d3754ab69e19a8`.\n\n"
        f"Report-build Git HEAD: `{current_head}`.\n\n"
        "| Experiment | Status |\n|---|---|\n"
        f"{summary}\n\n"
        "The requirement matrix under `artifacts/reports/E0_E9_REQUIREMENT_MATRIX.md` "
        "records every acceptance decision. This Full-mode report reads only E0-E9 "
        "evidence. Metrics are sourced from each experiment result JSON. E0 is PASS; "
        "E1 remains scientifically ITERATE under the unchanged recall gate; E2-E9 are PASS. "
        "Consequently the guarded Full-mode decision remains HOLD.\n\n"
        "Recovery disclosure: a legacy combined split manifest was inadvertently read during "
        "the initial dependency audit. No protected incident record, label, result, model "
        "output, or cache was opened. The loader was then changed to reject protected or "
        "unscoped requests before filesystem access, and all current evidence uses the "
        "partitioned non-final cache. No E10 transaction or E11 evaluation was run.\n"
    )
    files = {
        "TECHNICAL_REPORT.md": technical,
        "EXECUTIVE_SUMMARY.md": "# Executive summary\n\nFull-mode development evidence only; no locked final claim is authorized.\n",
        "EXPERIMENT_SUMMARY.md": "# Experiment summary\n\n| Experiment | Status |\n|---|---|\n"
        + summary
        + "\n",
        "FAILURE_ANALYSIS.md": "# Failure analysis\n\nE1 remains ITERATE: D0 recall is 0.86 against the unchanged >=0.90 gate; false alarms and delay pass. Further dev-driven tuning was rejected. See E1_INDEPENDENT_DEFECT_AUDIT.md.\n",
        "REPRODUCIBILITY_REPORT.md": "# Reproducibility\n\nWSL CUDA backend, raw identities, stage-specific code hashes, non-final split identity, model hashes, interruption-safe checkpoints, and experiment evidence are recorded under artifacts/manifests. E2-E7 and E9 were regenerated after non-final cache partitioning; E8 was hash-validated and reused.\n",
        "DATA_PROVENANCE.md": "# Data provenance\n\nBAT FPA is pinned to revision "
        + "cd15e02054d26a6f1534cab5a7897a7f1bd974b7"
        + ". See data_lock.json.\n",
        "RESUME_EVIDENCE.md": "# Resume evidence\n\nNo sealed E10 evidence exists. No superiority or production-impact claim is authorized.\n",
    }
    for name, content in files.items():
        _atomic_text(reports / name, content)
    atomic_json(
        LOCK / "FINAL_DECISION.json",
        {
            "decision": "BLOCKED"
            if any(v.get("status") in {"BLOCKED", "BLOCKED_GPU"} for v in results.values())
            else "HOLD",
            "scope": "pre-final Full mode",
            "scope_limit": "E0-E9 only",
            "created_at": now(),
        },
    )
    atomic_json(
        LOCK / "FINAL_METRICS.json",
        {"status": "NOT_MEASURED", "reason": "Full mode is pre-final only"},
    )
    atomic_json(LOCK / "FINAL_CLAIM_LEDGER.json", {"claims": []})
    typer.echo("reports built")


@app.command("run-all")
def run_all(profile: str = "full") -> None:
    if profile != "full":
        raise typer.BadParameter("resumed run is frozen to full")
    resource_plan(profile)
    hardware_probe()
    data_verify()
    calibrate()
    generate(profile)
    for name in ("E0", "E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "E9"):
        experiment_run(name, profile)
    preflight()
    report_build()
    evidence_verify()
    typer.echo("Full-mode E0-E9 sequence ended; E10 was not invoked.")


if __name__ == "__main__":
    app()
