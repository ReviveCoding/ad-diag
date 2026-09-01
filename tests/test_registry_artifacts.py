import pytest

from ad_diag.registry_artifacts import finalize_stages, wilson_interval


def test_wilson_interval_is_bounded_and_contains_point() -> None:
    interval = wilson_interval(0.75, 100)
    assert 0 <= interval["lower_95"] <= interval["point"] <= interval["upper_95"] <= 1


@pytest.mark.parametrize("point,n", [(-0.1, 10), (1.1, 10), (0.5, 0)])
def test_wilson_interval_rejects_invalid_inputs(point: float, n: int) -> None:
    with pytest.raises(ValueError):
        wilson_interval(point, n)


def test_scoped_registry_finalization_rejects_unknown_stage_before_writes() -> None:
    with pytest.raises(ValueError, match="unknown stages"):
        finalize_stages(("E0", "E99"))
