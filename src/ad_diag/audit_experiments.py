from __future__ import annotations

from ad_diag.util import ROOT, atomic_json, load_json, now, sha

FINDINGS = {
    "E2": [
        "R3 one-versus-two GPU worker benchmark and frozen scheduler are absent",
        "required calibration curves, ECE, per-label thresholds, and slice metrics are absent",
    ],
    "E3": [
        "conflicting-evidence and campaign-regime slices are derived rather than independently injected",
        "unseen compound combinations are not proven disjoint from training combinations",
    ],
    "E7": [
        "downstream RCA, recovery, wrong-remediation, unsupported-evidence, and cost metrics are absent",
    ],
    "E8": [
        "simulation contains only one signature and does not exercise the full governed memory corpus",
        "retrieval precision, critical wrong action, and memory-size metrics are absent",
        "policy thresholds lack recorded tuning and freeze provenance",
    ],
    "E9": [
        "required B1, B3, B4, and C5 candidates are absent",
        "RCA-correctness versus RecoveryRatio scatter/paired analysis is absent",
        "abstention/escalation protection analysis is absent",
    ],
}


def main() -> None:
    split = ROOT / "artifacts/manifests/split_full.json"
    split_hash = sha(split)
    audit = {"created_at": now(), "split_manifest_sha256": split_hash, "findings": FINDINGS}
    for experiment, findings in FINDINGS.items():
        path = ROOT / f"artifacts/experiments/{experiment}/result.json"
        result = load_json(path, {})
        result["status"] = "ITERATE"
        result["reason"] = "; ".join(findings)
        result["audit"] = {"split_manifest_sha256": split_hash, "findings": findings}
        atomic_json(path, result)
    atomic_json(ROOT / "artifacts/manifests/nonfinal_experiment_audit.json", audit)


if __name__ == "__main__":
    main()
