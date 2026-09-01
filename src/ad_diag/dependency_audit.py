from __future__ import annotations

import json
from typing import Any

from ad_diag.registry_artifacts import _atomic_text
from ad_diag.util import ROOT, atomic_json, load_json, now, sha

MAN = ROOT / "artifacts" / "manifests"
EXP = ROOT / "artifacts" / "experiments"

# This is a semantic dependency map, not a stage-number ordering assumption.
# E0's normal twin and E1's selected detector are not inputs to the later
# experiments; those experiments build directly from the non-final incident
# generator and their explicitly listed model/artifact dependencies.
DEPENDENCIES: dict[str, dict[str, Any]] = {
    "E2": {
        "direct": ["non-final incidents", "R0-R3 models", "CUDA runtime"],
        "transitive": [],
        "e0_upstream": False,
        "e1_upstream": False,
    },
    "E3": {
        "direct": ["non-final incidents", "E2 frozen B2"],
        "transitive": ["E2 calibration and model identity"],
        "e0_upstream": False,
        "e1_upstream": False,
    },
    "E4": {
        "direct": ["non-final dev incidents", "Qwen identity", "prompt/evaluator schema"],
        "transitive": [],
        "e0_upstream": False,
        "e1_upstream": False,
    },
    "E5": {
        "direct": ["policy incidents", "E2 calibration", "E4 outputs", "E6 policy outputs"],
        "transitive": ["B2 and Qwen identities"],
        "e0_upstream": False,
        "e1_upstream": False,
    },
    "E6": {
        "direct": ["train/calibration/policy incidents", "agent outputs", "E2", "E5"],
        "transitive": ["B2, Qwen, router, and reliability feature identities"],
        "e0_upstream": False,
        "e1_upstream": False,
    },
    "E7": {
        "direct": ["dev/policy incidents", "E2 frozen B2", "versioned corpus", "MiniLM"],
        "transitive": ["E2 calibration and model identity"],
        "e0_upstream": False,
        "e1_upstream": False,
    },
    "E8": {
        "direct": ["chronological memory simulation", "frozen memory policy"],
        "transitive": [],
        "e0_upstream": False,
        "e1_upstream": False,
    },
    "E9": {
        "direct": ["policy incidents", "E2", "E3", "E4", "E5", "E6", "CRN replay"],
        "transitive": ["B2, B3, B4, C5, router, and reliability identities"],
        "e0_upstream": False,
        "e1_upstream": False,
    },
}


def _artifact_rows(manifest: dict[str, Any]) -> tuple[list[dict[str, Any]], bool]:
    rows: list[dict[str, Any]] = []
    valid = True
    for recorded in manifest.get("inputs", []):
        relative = str(recorded["path"])
        path = ROOT / relative
        exists = path.is_file()
        actual = sha(path) if exists else None
        matches = exists and actual == recorded.get("sha256")
        rows.append(
            {
                "path": relative,
                "recorded_sha256": recorded.get("sha256"),
                "current_sha256": actual,
                "hash_matches": matches,
            }
        )
        valid = valid and matches
    return rows, valid


def build_dependency_audit() -> dict[str, Any]:
    split_path = MAN / "split_full_nonfinal.json"
    current_split_sha = sha(split_path)
    stages: dict[str, Any] = {}
    for stage, dependency in DEPENDENCIES.items():
        input_path = MAN / f"{stage.lower()}_input_manifest.json"
        config_path = MAN / f"{stage.lower()}_config_snapshot.json"
        result_path = EXP / stage / "result.json"
        input_manifest = load_json(input_path, {})
        config_manifest = load_json(config_path, {})
        result = load_json(result_path, {})
        artifact_rows, coverage_hashes_match = _artifact_rows(input_manifest)
        recorded_split_sha = input_manifest.get("split_manifest_sha256")
        split_identity_matches = recorded_split_sha == current_split_sha

        if stage == "E8" and coverage_hashes_match:
            reusable = True
            decision = (
                "Reusable: E8 is a standalone chronological memory-policy simulation; "
                "its two material coverage artifacts still match. The old generic split "
                "manifest field was not a semantic E8 input."
            )
        else:
            reusable = False
            decision = (
                "Invalidated: the prior run recorded the legacy combined-cache split identity. "
                "Regenerate from the role-partitioned non-final cache; identity-valid per-request "
                "model outputs may be reused, but the stage manifest/result must be refreshed."
            )
            if not coverage_hashes_match:
                decision += " One or more recorded coverage-artifact hashes also changed."

        stages[stage] = {
            **dependency,
            "recorded_input_manifest": str(input_path.relative_to(ROOT)).replace("\\", "/"),
            "recorded_split_manifest_sha256": recorded_split_sha,
            "current_nonfinal_split_manifest_sha256": current_split_sha,
            "split_identity_matches": split_identity_matches,
            "recorded_coverage_artifacts": artifact_rows,
            "coverage_artifact_hashes_match": coverage_hashes_match,
            "recorded_code_identity": config_manifest.get("coverage_code_sha256"),
            "recorded_config_identity": config_manifest.get("experiments_config_sha256"),
            "result_sha256": sha(result_path) if result_path.is_file() else None,
            "result_status": result.get("status"),
            "reusable": reusable,
            "decision": decision,
            "completed_action": "REUSED" if reusable else "REGENERATED",
        }

    audit = {
        "kind": "e2_e9_dependency_invalidation_audit",
        "created_at": now(),
        "checkpoint_commit": "9c958e735c5d97fc174de02ce1d3754ab69e19a8",
        "current_nonfinal_split_manifest": str(split_path.relative_to(ROOT)).replace("\\", "/"),
        "current_nonfinal_split_manifest_sha256": current_split_sha,
        "protected_splits_accessed_by_audit": False,
        "e0_e1_dependency_conclusion": (
            "The E0 twin and E1 detector outputs are not material inputs to E2-E9. "
            "The independently discovered legacy combined-cache provenance defect invalidates "
            "E2-E7 and E9; E8 remains reusable."
        ),
        "stages": stages,
    }
    atomic_json(MAN / "e2_e9_dependency_invalidation.json", audit)

    lines = [
        "# E2-E9 dependency invalidation audit",
        "",
        "Checkpoint: `9c958e735c5d97fc174de02ce1d3754ab69e19a8`",
        "",
        "This audit reads only explicitly partitioned non-final metadata. It does not inspect a protected split or the legacy combined incident cache.",
        "",
        "The E0 normal twin and E1 detector outputs are not material inputs to E2-E9. The invalidation below is caused by the independently discovered legacy combined-cache provenance defect and its changed split identity.",
        "",
        "| Stage | Direct inputs | Transitive inputs | E0/E1 upstream | Recorded/current split identity | Decision |",
        "|---|---|---|---|---|---|",
    ]
    for stage, row in stages.items():
        upstream = f"{row['e0_upstream']}/{row['e1_upstream']}"
        identities = (
            f"`{str(row['recorded_split_manifest_sha256'])[:12]}` / `{current_split_sha[:12]}`"
        )
        decision = "REUSE" if row["reusable"] else "REGENERATE"
        cells = [
            stage,
            "; ".join(row["direct"]),
            "; ".join(row["transitive"]) or "none",
            upstream,
            identities,
            f"{decision}: {row['decision']}",
        ]
        lines.append("| " + " | ".join(cell.replace("|", "\\|") for cell in cells) + " |")
    _atomic_text(
        ROOT / "artifacts/reports/E2_E9_DEPENDENCY_INVALIDATION.md", "\n".join(lines) + "\n"
    )
    return audit


def build_e1_defect_audit() -> dict[str, Any]:
    coverage_path = MAN / "e1_trajectory_coverage.json"
    calibration_path = EXP / "E1" / "calibration_candidates.json"
    trajectory_path = EXP / "E1" / "fault_trajectories.parquet"
    result_path = EXP / "E1" / "result.json"
    coverage = load_json(coverage_path, {})
    result = load_json(result_path, {})
    selected = str(result["selected"])
    selected_metrics = result["metrics"]["candidates"][selected]
    audit = {
        "kind": "e1_independent_defect_audit",
        "created_at": now(),
        "checkpoint_commit": "9c958e735c5d97fc174de02ce1d3754ab69e19a8",
        "concrete_defect": (
            "The old fallback minimized false alarms again after the noncompensatory "
            "false-alarm constraint was already satisfied, selecting an almost inert detector."
        ),
        "correction": (
            "Keep false alarms <=0.25 as a hard fallback constraint, then maximize recall; "
            "break ties by delay and compute. This matches the pre-existing calibration fallback."
        ),
        "thresholds_changed": False,
        "detectors_or_hyperparameters_changed": False,
        "additional_experiment_run": False,
        "dev_metrics_used_for_detector_tuning": False,
        "selected_fallback": selected,
        "selected_metrics": selected_metrics,
        "fixed_gates": {
            "event_recall_min": 0.90,
            "false_alarms_per_campaign_day_max": 0.25,
            "median_detection_delay_intervals_max": 96,
        },
        "eligible": result["metrics"]["eligible"],
        "status": result["status"],
        "conclusion": (
            "No omitted detector or remaining independently justified implementation defect "
            "was found. E1 remains ITERATE; further changes based on observed dev performance "
            "would be dev-set overfitting."
        ),
        "artifacts": {
            "coverage": {
                "path": str(coverage_path.relative_to(ROOT)),
                "sha256": sha(coverage_path),
            },
            "calibration": {
                "path": str(calibration_path.relative_to(ROOT)),
                "sha256": sha(calibration_path),
                "dev_metrics_used_for_tuning": load_json(calibration_path, {}).get(
                    "dev_metrics_used_for_tuning"
                ),
            },
            "trajectory": {
                "path": str(trajectory_path.relative_to(ROOT)),
                "sha256": sha(trajectory_path),
            },
            "result": {"path": str(result_path.relative_to(ROOT)), "sha256": sha(result_path)},
        },
        "cuda": coverage.get("cuda"),
        "lightgbm": coverage.get("lightgbm"),
        "protected_splits_accessed": False,
    }
    atomic_json(MAN / "e1_independent_defect_audit.json", audit)
    metrics = selected_metrics
    report = (
        "# E1 independent defect audit\n\n"
        f"Status: **{audit['status']}**. Selected safe fallback: **{selected}**.\n\n"
        "The fixed gates remain event recall >= 0.90, false alarms <= 0.25 per "
        "campaign-day, and median delay <= 96 intervals. "
        f"{selected} measured recall {metrics['event_recall']:.4f}, false alarms "
        f"{metrics['false_alarms_per_campaign_day']:.4f}, and median delay "
        f"{metrics['median_detection_delay_intervals']:.1f}.\n\n"
        "The audit found one reporting/selection defect: the prior fallback minimized false "
        "alarms a second time after satisfying the hard safety constraint, which selected a "
        "nearly inert detector. The corrected fallback keeps the threshold fixed and maximizes "
        "recall inside the safe set, matching the calibration fallback. No detector, feature, "
        "threshold, or hyperparameter changed, and the CUDA tournament was not rerun.\n\n"
        "No further independently justified implementation defect or omitted D0-D5 detector "
        "was found. Further tuning from the observed dev result would be dev-set overfitting, "
        "so the negative generalization result is preserved.\n"
    )
    _atomic_text(ROOT / "artifacts/reports/E1_INDEPENDENT_DEFECT_AUDIT.md", report)
    return audit


def close_dependency_audit() -> dict[str, Any]:
    path = MAN / "e2_e9_dependency_invalidation.json"
    audit = load_json(path, {})
    if audit.get("kind") != "e2_e9_dependency_invalidation_audit":
        raise RuntimeError("initial dependency invalidation audit is unavailable")
    current_split_sha = sha(MAN / "split_full_nonfinal.json")
    for stage, row in audit["stages"].items():
        current_manifest = load_json(MAN / f"{stage.lower()}_input_manifest.json", {})
        current_artifacts, artifact_hashes_match = _artifact_rows(current_manifest)
        current_split_matches = current_manifest.get("split_manifest_sha256") == current_split_sha
        row["completed_action"] = "REUSED" if row["reusable"] else "REGENERATED"
        row["closure_validation"] = {
            "current_input_manifest_sha256": sha(MAN / f"{stage.lower()}_input_manifest.json"),
            "current_split_manifest_sha256": current_split_sha,
            "split_identity_matches": current_split_matches,
            "coverage_artifact_hashes_match": artifact_hashes_match,
            "coverage_artifacts": current_artifacts,
            "valid": current_split_matches and artifact_hashes_match,
        }
    audit["closure_at"] = now()
    audit["closure_valid"] = all(
        row["closure_validation"]["valid"] for row in audit["stages"].values()
    )
    atomic_json(path, audit)

    lines = [
        "# E2-E9 dependency invalidation audit",
        "",
        "Checkpoint: `9c958e735c5d97fc174de02ce1d3754ab69e19a8`",
        "",
        "The initial audit used only explicitly partitioned non-final metadata after the loader correction. E0 and E1 outputs were not material inputs to E2-E9.",
        "",
        "| Stage | Initial decision | Completed action | Closure validation | Reason |",
        "|---|---|---|---|---|",
    ]
    for stage, row in audit["stages"].items():
        initial = "REUSE" if row["reusable"] else "REGENERATE"
        closure = "VALID" if row["closure_validation"]["valid"] else "INVALID"
        cells = [stage, initial, row["completed_action"], closure, row["decision"]]
        lines.append("| " + " | ".join(cell.replace("|", "\\|") for cell in cells) + " |")
    _atomic_text(
        ROOT / "artifacts/reports/E2_E9_DEPENDENCY_INVALIDATION.md", "\n".join(lines) + "\n"
    )
    return audit


if __name__ == "__main__":
    print(json.dumps(build_dependency_audit(), indent=2))
