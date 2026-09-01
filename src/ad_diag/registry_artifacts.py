from __future__ import annotations

import hashlib
import html
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

from ad_diag.util import ROOT, atomic_json, load_json, now, sha

MAN = ROOT / "artifacts" / "manifests"
EXP = ROOT / "artifacts" / "experiments"

CANDIDATES = {
    "E0": ["Criteo anchors", "BAT anchors", "normal telemetry twin"],
    "E1": ["D0", "D1", "D2", "D3", "D4", "D5"],
    "E2": ["R0", "R1", "R2", "R3"],
    "E3": ["frozen B2"],
    "E4": ["B3", "B4"],
    "E5": ["B4 all-agent", "C5 hybrid"],
    "E6": ["forced B4", "selective C5", "equal-capacity B2"],
    "E7": ["RAG0", "RAG1", "RAG2", "RAG3", "RAG4"],
    "E8": ["static RAG", "append-only memory", "governed memory"],
    "E9": ["B0", "B1", "B2", "B3", "B4", "C5"],
}

COMMON_CODE_PATHS = (
    "src/ad_diag/contract_coverage.py",
    "src/ad_diag/registry_artifacts.py",
    "src/ad_diag/util.py",
)

STAGE_CODE_PATHS = {
    "E0": ("src/ad_diag/digital_twin.py",),
    "E1": ("src/ad_diag/detectors.py", "src/ad_diag/digital_twin.py"),
    "E2": ("src/ad_diag/pipeline.py", "src/ad_diag/simulator/core.py"),
    "E3": ("src/ad_diag/pipeline.py", "src/ad_diag/simulator/core.py"),
    "E4": (
        "src/ad_diag/agents/runtime.py",
        "src/ad_diag/diagnostic_tools.py",
        "src/ad_diag/pipeline.py",
        "src/ad_diag/simulator/core.py",
    ),
    "E5": ("src/ad_diag/pipeline.py", "src/ad_diag/simulator/core.py"),
    "E6": (
        "src/ad_diag/agents/runtime.py",
        "src/ad_diag/pipeline.py",
        "src/ad_diag/simulator/core.py",
    ),
    "E7": (
        "src/ad_diag/governance.py",
        "src/ad_diag/pipeline.py",
        "src/ad_diag/retrieval/__init__.py",
        "src/ad_diag/retrieval/runtime.py",
        "src/ad_diag/simulator/core.py",
    ),
    "E8": (
        "src/ad_diag/governance.py",
        "src/ad_diag/retrieval/__init__.py",
        "src/ad_diag/retrieval/runtime.py",
    ),
    "E9": (
        "src/ad_diag/agents/runtime.py",
        "src/ad_diag/pipeline.py",
        "src/ad_diag/simulator/core.py",
    ),
}


def wilson_interval(point: float, n: int, z: float = 1.959963984540054) -> dict[str, Any]:
    if n <= 0 or not 0 <= point <= 1:
        raise ValueError("Wilson interval requires n > 0 and a point in [0, 1]")
    denominator = 1 + z * z / n
    center = (point + z * z / (2 * n)) / denominator
    radius = z * math.sqrt(point * (1 - point) / n + z * z / (4 * n * n)) / denominator
    return {
        "method": "Wilson score, descriptive 95% interval",
        "n": n,
        "point": point,
        "lower_95": max(0.0, center - radius),
        "upper_95": min(1.0, center + radius),
    }


def _series(stage: str, result: dict[str, Any]) -> tuple[list[str], list[float]]:
    metrics = result["metrics"]
    if stage == "E0":
        values = metrics["anchor_comparisons"]
        return list(values), [float(values[name]["ks"]) for name in values]
    if stage == "E1":
        values = metrics["candidates"]
        return list(values), [float(values[name]["event_recall"]) for name in values]
    if stage == "E2":
        values = metrics["candidates"]
        return list(values), [float(values[name]["macro_f1"]) for name in values]
    if stage == "E3":
        return list(metrics), [float(metrics[name]["micro_f1"]) for name in metrics]
    if stage == "E4":
        return ["B3", "B4"], [float(metrics[name]["exact_diagnosis_rate"]) for name in ("B3", "B4")]
    if stage == "E5":
        e5_names = ["B4_all_agent", "C5_hybrid"]
        return e5_names, [float(metrics[name]["exact_diagnosis_rate"]) for name in e5_names]
    if stage == "E6":
        curve = metrics["operating_curves"]
        return [f"{100 * row['human_review_rate']:.0f}%" for row in curve], [
            float(row["recovery_ratio"]) for row in curve
        ]
    if stage == "E7":
        e7_names = [f"RAG{index}" for index in range(5)]
        return e7_names, [float(metrics[name]["recovery_ratio"]) for name in e7_names]
    if stage == "E8":
        return ["static", "append-only", "governed"], [
            float(metrics["static_future_rca"]),
            float(metrics["append_only_future_rca"]),
            float(metrics["governed_future_rca"]),
        ]
    e9_names = ["B0", "B1", "B2", "B3", "B4", "C5"]
    return e9_names, [float(metrics[name]["recovery_ratio_mean"]) for name in e9_names]


def _primary(stage: str, result: dict[str, Any]) -> tuple[str, float, int]:
    metrics = result["metrics"]
    if stage == "E0":
        return "hourly_profile_correlation", float(metrics["hourly_profile_correlation"]), 24
    if stage == "E1":
        selected = str(result["selected"])
        return (
            f"{selected}.event_recall",
            float(metrics["candidates"][selected]["event_recall"]),
            50,
        )
    if stage == "E2":
        selected = str(result["selected"])
        return f"{selected}.macro_f1", float(metrics["candidates"][selected]["macro_f1"]), 900
    if stage == "E3":
        row = metrics["routine_single"]
        return "routine_single.micro_f1", float(row["micro_f1"]), int(row["n"])
    if stage == "E4":
        return "B4.exact_diagnosis_rate", float(metrics["B4"]["exact_diagnosis_rate"]), 900
    if stage == "E5":
        return (
            "C5_hybrid.exact_diagnosis_rate",
            float(metrics["C5_hybrid"]["exact_diagnosis_rate"]),
            600,
        )
    if stage == "E6":
        row = next(row for row in metrics["operating_curves"] if row["human_review_rate"] == 0.2)
        return "20pct_review.recovery_ratio", float(row["recovery_ratio"]), 600
    if stage == "E7":
        return "RAG4.recovery_ratio", float(metrics["RAG4"]["recovery_ratio"]), 1500
    if stage == "E8":
        return "governed_future_rca", float(metrics["governed_future_rca"]), 400
    return "C5.recovery_ratio_mean", float(metrics["C5"]["recovery_ratio_mean"]), 600


def _atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=".tmp-", suffix=path.suffix)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(value)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _write_svg(path: Path, stage: str, labels: list[str], values: list[float]) -> None:
    width, height = 960, 480
    chart_top, chart_bottom = 55, 390
    bar_width = max(24, int(760 / max(len(values), 1)))
    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="30" y="32" font-family="sans-serif" font-size="22">{html.escape(stage)} measured summary</text>',
        f'<line x1="55" y1="{chart_bottom}" x2="930" y2="{chart_bottom}" stroke="#333"/>',
    ]
    spacing = 860 / max(len(values), 1)
    for index, (label, value) in enumerate(zip(labels, values, strict=True)):
        bounded = max(0.0, min(1.0, value))
        x = 65 + index * spacing
        bar_height = bounded * (chart_bottom - chart_top)
        y = chart_bottom - bar_height
        elements.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{min(bar_width, spacing - 8):.1f}" height="{bar_height:.1f}" fill="#2563eb"/>'
        )
        elements.append(
            f'<text x="{x:.1f}" y="{y - 6:.1f}" font-family="sans-serif" font-size="12">{value:.3f}</text>'
        )
        elements.append(
            f'<text x="{x:.1f}" y="{chart_bottom + 20}" font-family="sans-serif" font-size="10">{html.escape(label[:20])}</text>'
        )
    elements.append("</svg>\n")
    _atomic_text(path, "\n".join(elements))


def finalize_stages(stages: tuple[str, ...], *, update_closure: bool = False) -> dict[str, Any]:
    contract_sha = sha(ROOT / "CODEX_AD_DIAG_MASTER_PROMPT.md")
    config_sha = sha(ROOT / "configs/experiments.yaml")
    summary: dict[str, Any] = {"created_at": now(), "stages": {}, "final_splits_accessed": False}
    unknown = set(stages) - set(CANDIDATES)
    if unknown:
        raise ValueError(f"unknown stages: {sorted(unknown)}")
    for stage in stages:
        code_relatives = tuple(dict.fromkeys((*COMMON_CODE_PATHS, *STAGE_CODE_PATHS[stage])))
        code_hashes = {relative: sha(ROOT / relative) for relative in code_relatives}
        code_sha = hashlib.sha256(
            json.dumps(code_hashes, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        result_path = EXP / stage / "result.json"
        result = load_json(result_path, {})
        if not result:
            raise RuntimeError(f"missing {stage} result")
        input_rows = []
        for relative in result.get("coverage_artifacts", []):
            path = ROOT / relative
            if path.exists() and path.is_file():
                input_rows.append(
                    {"path": relative, "bytes": path.stat().st_size, "sha256": sha(path)}
                )
        config_manifest = MAN / f"{stage.lower()}_config_snapshot.json"
        input_manifest = MAN / f"{stage.lower()}_input_manifest.json"
        candidate_manifest = MAN / f"{stage.lower()}_candidate_manifest.json"
        interval_manifest = MAN / f"{stage.lower()}_statistical_intervals.json"
        atomic_json(
            config_manifest,
            {
                "kind": "experiment_config_snapshot",
                "stage": stage,
                "profile": "full",
                "contract_sha256": contract_sha,
                "experiments_config_sha256": config_sha,
                "coverage_code_sha256": code_sha,
                "coverage_code_files": code_hashes,
                "final_splits_accessed": False,
            },
        )
        atomic_json(
            input_manifest,
            {
                "kind": "experiment_input_manifest",
                "stage": stage,
                "inputs": input_rows,
                "split_manifest_sha256": sha(MAN / "split_full_nonfinal.json"),
                "final_splits_accessed": False,
            },
        )
        atomic_json(
            candidate_manifest,
            {
                "kind": "experiment_candidate_manifest",
                "stage": stage,
                "candidates": CANDIDATES[stage],
                "final_splits_accessed": False,
            },
        )
        metric, point, n = _primary(stage, result)
        interval = wilson_interval(point, n)
        if stage == "E9":
            interval["paired_recovery_vs_B2"] = result["metrics"]["paired_recovery_vs_B2"]
        atomic_json(
            interval_manifest,
            {
                "kind": "statistical_intervals",
                "stage": stage,
                "metric": metric,
                "interval": interval,
                "final_splits_accessed": False,
            },
        )
        labels, values = _series(stage, result)
        figure = EXP / stage / "summary.svg"
        _write_svg(figure, stage, labels, values)
        registry = [
            str(config_manifest.relative_to(ROOT)).replace("\\", "/"),
            str(input_manifest.relative_to(ROOT)).replace("\\", "/"),
            str(candidate_manifest.relative_to(ROOT)).replace("\\", "/"),
            str(interval_manifest.relative_to(ROOT)).replace("\\", "/"),
            str(figure.relative_to(ROOT)).replace("\\", "/"),
            f"artifacts/experiments/{stage}/REPORT.md",
        ]
        result["registry_artifacts"] = registry
        atomic_json(result_path, result)
        report = (
            f"# {stage}\n\nStatus: {result['status']}\n\nReason: {result.get('reason', '')}\n\n"
            f"Acceptance: `{json.dumps(result.get('acceptance', {}), sort_keys=True)}`\n\n"
            f"Primary interval: `{json.dumps(interval, sort_keys=True)}`\n\n"
            "## Registry artifacts\n\n" + "\n".join(f"- `{path}`" for path in registry) + "\n"
        )
        _atomic_text(EXP / stage / "REPORT.md", report)
        summary["stages"][stage] = {"status": result["status"], "registry_artifacts": registry}
    if update_closure:
        atomic_json(MAN / "e0_e9_registry_closure.json", summary)
    return summary


def finalize_all() -> dict[str, Any]:
    return finalize_stages(tuple(f"E{index}" for index in range(10)), update_closure=True)


if __name__ == "__main__":
    print(json.dumps(finalize_all(), indent=2))
