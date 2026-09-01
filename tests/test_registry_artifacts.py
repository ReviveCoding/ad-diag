import pytest

from ad_diag.registry_artifacts import wilson_interval


def test_wilson_interval_is_bounded_and_contains_point() -> None:
    interval = wilson_interval(0.75, 100)
    assert 0 <= interval["lower_95"] <= interval["point"] <= interval["upper_95"] <= 1


@pytest.mark.parametrize("point,n", [(-0.1, 10), (1.1, 10), (0.5, 0)])
def test_wilson_interval_rejects_invalid_inputs(point: float, n: int) -> None:
    with pytest.raises(ValueError):
        wilson_interval(point, n)
