from __future__ import annotations

import numpy as np
import pytest

from ad_diag import e1_v2_candidate_v3 as runner
from ad_diag.detectors import alarm_onsets, pelt_change_flags, two_sided_interval_violation


def _protocol() -> dict[str, object]:
    return dict(runner.load_json(runner.PROTOCOL_PATH))


def test_corrected_program_has_master_contract_families_and_budget() -> None:
    protocol = _protocol()
    specs = runner.enumerate_candidate_specs(protocol)
    counts = {
        family: sum(spec.detector == family for spec in specs)
        for family in ("D0", "D1", "D2", "D3", "D4", "D5")
    }
    assert counts == {"D0": 98, "D1": 54, "D2": 36, "D3": 144, "D4": 360, "D5": 12}
    assert len(specs) == len({spec.identity for spec in specs}) == 704
    assert all(spec.model_config_id is None for spec in specs if spec.detector == "D5")
    assert all(
        spec.model_config_id is not None for spec in specs if spec.detector in {"D2", "D3", "D4"}
    )


def test_two_sided_interval_detects_both_tails_and_rejects_crossing() -> None:
    observed = np.asarray([5.0, 15.0, 25.0])
    lower = np.asarray([10.0, 10.0, 10.0])
    upper = np.asarray([20.0, 20.0, 20.0])
    assert two_sided_interval_violation(observed, lower, upper).tolist() == [True, False, True]
    with pytest.raises(ValueError, match="crossing"):
        two_sided_interval_violation(observed, upper, lower)


def test_corrected_d2_requires_q10_q50_q90() -> None:
    case = runner.CalibrationCase(
        "c",
        np.full(200, 50.0),
        np.full(200, 100.0),
        100,
        0.5,
        "a",
        lower=np.full(200, 60.0),
        median=np.full(200, 100.0),
        upper=None,
    )
    spec = runner.CandidateSpec("id", "D2", {"consecutive": 1}, "model")
    with pytest.raises(ValueError, match="q10/q50/q90"):
        runner.evaluate_candidate(spec, [case])


def test_pelt_change_flags_preserves_multiple_breakpoint_events(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakePelt:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def fit(self, _values: object) -> FakePelt:
            return self

        def predict(self, **_kwargs: object) -> list[int]:
            return [5, 10, 15]

    monkeypatch.setattr("ad_diag.detectors.rpt.Pelt", FakePelt)
    flags = pelt_change_flags(np.arange(15.0), penalty=1.0, min_size=3)
    assert alarm_onsets(flags).tolist() == [4, 9]


def test_d5_uses_no_quantile_models_and_retains_case_records() -> None:
    actual = np.concatenate([np.full(100, 100.0), np.full(100, 30.0)])
    case = runner.CalibrationCase("c", actual, np.full(200, 100.0), 100, 0.7, "a")
    spec = runner.CandidateSpec("id", "D5", {"penalty": 1.0, "min_size": 3}, None)
    result = runner.evaluate_candidate(spec, [case])
    records = result["case_records"]
    assert isinstance(records, list) and records[0]["campaign_id"] == "c"


def test_v3_runner_never_exposes_validation_commands() -> None:
    parser = runner._parser()
    help_text = parser.format_help().lower()
    assert "construct-validation" not in help_text
    assert "evaluate-once" not in help_text


def test_v3_bundle_resume_rejects_stale_and_unmanifested_artifacts() -> None:
    assert runner.resume_bundle_decision(None, "expected", []) == "NEW"
    assert (
        runner.resume_bundle_decision(
            {"identity": "expected", "status": "RUNNING", "partial": True}, "expected", []
        )
        == "RESUME"
    )
    assert (
        runner.resume_bundle_decision(
            {"identity": "expected", "status": "COMPLETE", "partial": False}, "expected", []
        )
        == "REUSE"
    )
    with pytest.raises(RuntimeError, match="unmanifested"):
        runner.resume_bundle_decision(None, "expected", ["q0_1.txt"])
    with pytest.raises(RuntimeError, match="stale"):
        runner.resume_bundle_decision({"identity": "other", "status": "RUNNING"}, "expected", [])
