from __future__ import annotations

from ad_diag.diagnostic_tools import (
    DEFAULT_PARITY_PLAN,
    SPECIALIST_PRIVILEGES,
    TOOL_SIGNALS,
    execute_parity_plan,
    execute_tool,
    registry_sha256,
)
from ad_diag.simulator.core import generate_incidents


def test_all_declared_tools_return_stable_structured_evidence() -> None:
    incident = generate_incidents("smoke")[0]
    for name in TOOL_SIGNALS:
        first = execute_tool(name, incident)
        second = execute_tool(name, incident)
        assert first == second
        assert first["evidence_id"].startswith("tool-")
        assert set(first) == {
            "evidence_id",
            "tool",
            "values",
            "units",
            "time_window",
            "source_identity",
            "missingness",
            "confidence_interval",
        }
    assert len(registry_sha256()) == 64


def test_b3_b4_have_equal_real_tool_plan_and_distinct_specialist_privileges() -> None:
    incident = generate_incidents("smoke")[1]
    b3 = execute_parity_plan(incident, "B3")
    b4 = execute_parity_plan(incident, "B4")
    assert b3 == b4
    assert [row["tool"] for row in b3] == list(DEFAULT_PARITY_PLAN)
    assert len(set(SPECIALIST_PRIVILEGES.values())) == 4
