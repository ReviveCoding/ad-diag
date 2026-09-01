from __future__ import annotations

from typing import Any

from ad_diag.registry_artifacts import _atomic_text
from ad_diag.util import ROOT, atomic_json, load_json, now, sha

REQUIREMENTS: dict[str, dict[str, str]] = {
    "E0": {
        "models": "Criteo anchors; BAT anchors; 1.344M-row normal twin",
        "data": "verified Criteo/BAT; 500 campaign-disjoint chronological campaigns",
        "metrics": "Wasserstein, KS, quantiles, hourly correlation, ACF; KS<=0.25 and median error<=0.25",
        "cuda": "not required",
        "checks": "archetype stability; no future/final features; conversion reconciliation",
        "artifacts": "archive/profile/twin/split hashes; config/input/candidate/interval/figure/report",
    },
    "E1": {
        "models": "D0 seasonal; D1 MAD; D2 quantiles; D3 CUSUM; D4 EWMA; D5 PELT",
        "data": "known-onset 15-minute trajectories and normal campaign-days",
        "metrics": "recall>=0.90; false alarms<=0.25/day; delays, onset error, severity, p95 latency",
        "cuda": "D2-D4 CUDA device 0, num_gpu=1, RTX identity",
        "checks": "past-only features; no raw campaign ID; repeated prediction tolerance",
        "artifacts": "trajectory/twin/model hashes; config/input/candidate/interval/figure/report",
    },
    "E2": {
        "models": "R0 logistic; R1 random forest; R2 multiclass LGBM; R3 OVR LGBM",
        "data": "train/dev/calibration/policy isolation; per-fault and compound slices",
        "metrics": "top-1/top-3, macro/micro F1, Jaccard, log loss, Brier, ECE, thresholds",
        "cuda": "R2/R3 CUDA device 0; measured 1-vs-2 scheduler benchmark",
        "checks": "calibration-only calibration; policy-only thresholds; forbidden features",
        "artifacts": "model/build/split hashes; config/input/candidate/interval/figure/report",
    },
    "E3": {
        "models": "frozen B2",
        "data": "routine, compound, severity, missing, conflict, unseen pair, regime, corruption",
        "metrics": "complete calibration and RCA table per independently injected slice",
        "cuda": "inherits frozen B2 CUDA evidence",
        "checks": "campaign disjointness; unseen-pair proof; no label feature/final tuning",
        "artifacts": "challenge/split hashes; config/input/candidate/interval/figure/report",
    },
    "E4": {
        "models": "B3 monolithic; B4 orchestrator plus four specialists",
        "data": "900 non-final dev incidents; compound and OOD-like slices",
        "metrics": "F1, tool/evidence precision, redundancy, unsupported evidence, cost, latency",
        "cuda": "pinned Qwen BF16 cuda:0 with RTX/model/tokenizer identity",
        "checks": "equal budgets/corpus/evidence; structured tools; identity-validated caches",
        "artifacts": "900-output/tool-trace hashes; config/input/candidate/interval/figure/report",
    },
    "E5": {
        "models": "B4; C5 hybrid; IsolationForest; Mahalanobis ablation",
        "data": "train-routine OOD fit; policy-only router; hard slices",
        "metrics": "RCA, hard-slice RCA, invocation, calls, tokens, latency, recovery, safety",
        "cuda": "reuses verified B2/B4 CUDA artifacts",
        "checks": "policy-only tau/gamma/c_min; valid E4 lineage; no final data",
        "artifacts": "router/output/split hashes; config/input/candidate/interval/figure/report",
    },
    "E6": {
        "models": "reliability critic; forced B4; selective C5; equal-capacity B2",
        "data": "disjoint 600 train/600 calibration/600 policy agent-output sets",
        "metrics": "Brier; 5/10/20/30% risk/recovery/safety curves; 20% primary capacity",
        "cuda": "reuses verified Qwen/B2 artifacts; no fallback",
        "checks": "predecision allowlist; shuffle; ablations; same reviewer CRN",
        "artifacts": "dataset/model/calibration hashes; config/input/candidate/interval/figure/report",
    },
    "E7": {
        "models": "RAG0 none; RAG1 BM25; RAG2 dense; RAG3 hybrid; RAG4 temporal",
        "data": "versioned corpus and 1,500 dev/policy queries",
        "metrics": "Recall@5, MRR, precision@5, RCA, recovery, safety, evidence, latency/cost",
        "cuda": "pinned MiniLM full embedding pass on RTX cuda:0",
        "checks": "valid-time/status filtering; zero temporal leaks; non-final tuning",
        "artifacts": "corpus/model/output hashes; config/input/candidate/interval/figure/report",
    },
    "E8": {
        "models": "static RAG; append-only memory; governed memory",
        "data": "four chronological signature lifecycles with engineering changes",
        "metrics": "future RCA, stale error, retrieval precision, wrong action, retirement, size",
        "cuda": "not required",
        "checks": "frozen policy thresholds; no pre-change retirement; no final data",
        "artifacts": "snapshot/output hashes; config/input/candidate/interval/figure/report",
    },
    "E9": {
        "models": "B0, B1, B2, B3, B4, C5",
        "data": "paired non-final policy/challenge CRN replay",
        "metrics": "RCA/recovery correlation, paired CIs, safety, abstention protection",
        "cuda": "B3/B4 Qwen BF16 cuda:0 with RTX runtime identity",
        "checks": "equal B2/C5 review capacity/stream; no final access",
        "artifacts": "agent/replay/paired hashes; config/input/candidate/interval/figure/report",
    },
}


def _missing_registry(result: dict[str, Any]) -> list[str]:
    return [path for path in result.get("registry_artifacts", []) if not (ROOT / path).exists()]


def main() -> None:
    split_hash = sha(ROOT / "artifacts/manifests/split_full_nonfinal.json")
    findings: dict[str, list[str]] = {}
    matrix: dict[str, Any] = {}
    for stage, requirements in REQUIREMENTS.items():
        path = ROOT / f"artifacts/experiments/{stage}/result.json"
        result = load_json(path, {})
        failed = [name for name, passed in result.get("acceptance", {}).items() if not passed]
        missing = _missing_registry(result)
        stage_findings = [f"failed acceptance: {name}" for name in failed]
        stage_findings += [f"missing registry artifact: {value}" for value in missing]
        if stage_findings and result.get("status") == "PASS":
            result["status"] = "ITERATE"
            result["reason"] = "; ".join(stage_findings)
            atomic_json(path, result)
        findings[stage] = stage_findings
        matrix[stage] = {
            "requirements": requirements,
            "acceptance": result.get("acceptance", {}),
            "findings": stage_findings,
            "status": result.get("status"),
            "final_splits_accessed": result.get("final_splits_accessed"),
        }
    audit = {
        "created_at": now(),
        "kind": "e0_e9_master_contract_audit",
        "split_manifest_sha256": split_hash,
        "requirements": matrix,
        "findings": findings,
        "final_splits_accessed": False,
    }
    atomic_json(ROOT / "artifacts/manifests/nonfinal_experiment_audit.json", audit)
    atomic_json(ROOT / "artifacts/manifests/e0_e9_requirement_matrix.json", audit)
    header = (
        "# E0-E9 master-contract requirement matrix\n\n"
        "Scope: Full-mode development evidence only. E10 and E11 were not accessed.\n\n"
        "| Stage | Models/baselines | Data/slices | Metrics/thresholds | CUDA | "
        "Statistics/leakage | Provenance/artifacts | Findings | Status |\n"
        "|---|---|---|---|---|---|---|---|---|\n"
    )
    lines = []
    for stage, row in matrix.items():
        req = row["requirements"]
        gap = "none" if not row["findings"] else "<br>".join(row["findings"])
        cells = [
            stage,
            req["models"],
            req["data"],
            req["metrics"],
            req["cuda"],
            req["checks"],
            req["artifacts"],
            gap,
            str(row["status"]),
        ]
        lines.append("| " + " | ".join(cell.replace("|", "\\|") for cell in cells) + " |")
    report = header + "\n".join(lines) + "\n"
    _atomic_text(ROOT / "artifacts/reports/E0_E9_REQUIREMENT_MATRIX.md", report)
    _atomic_text(ROOT / "artifacts/reports/E2_E3_E7_E8_E9_REQUIREMENT_MATRIX.md", report)


if __name__ == "__main__":
    main()
