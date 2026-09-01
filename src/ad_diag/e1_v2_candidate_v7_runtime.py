from __future__ import annotations

from collections.abc import Callable, Mapping

from ad_diag import e1_v2_candidate_v7 as v7


def reuse_or_recompute_exact_components(
    validity: Mapping[str, bool],
    reuse: Callable[[str], None],
    recompute: Callable[[str], None],
) -> dict[str, str]:
    """Future authorized execution hook; it never changes the frozen candidate program."""
    return v7.materialize_components(validity, reuse, recompute)


def publish_completed_lock(payload: Mapping[str, object]) -> None:
    """Publish last, after every referenced artifact has been independently validated."""
    v7.write_candidate_lock(payload)
