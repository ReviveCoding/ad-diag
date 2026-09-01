from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import ruptures as rpt


def interval_violation(observed: np.ndarray, lower: np.ndarray) -> np.ndarray:
    return np.asarray(observed < lower, dtype=bool)


def two_sided_interval_violation(
    observed: np.ndarray, lower: np.ndarray, upper: np.ndarray
) -> np.ndarray:
    """Return q10/q90 interval violations without reordering crossed quantiles."""
    actual = np.asarray(observed, dtype=float)
    low = np.asarray(lower, dtype=float)
    high = np.asarray(upper, dtype=float)
    if actual.shape != low.shape or actual.shape != high.shape:
        raise ValueError("observed, lower, and upper must have the same shape")
    if np.any(low > high):
        raise ValueError("quantile crossing makes the prediction interval invalid")
    return np.asarray((actual < low) | (actual > high), dtype=bool)


def alarm_onsets(flags: Sequence[bool] | np.ndarray) -> np.ndarray:
    """Return one alarm event at each false-to-true transition."""
    values = np.asarray(flags, dtype=bool)
    if not len(values):
        return np.asarray([], dtype=np.int64)
    previous = np.concatenate((np.asarray([False]), values[:-1]))
    return np.flatnonzero(values & ~previous)


def persistent_flags(flags: Sequence[bool] | np.ndarray, consecutive: int) -> np.ndarray:
    """Debounce a detector by requiring consecutive positive intervals."""
    if consecutive < 1:
        raise ValueError("consecutive must be at least one")
    values = np.asarray(flags, dtype=bool)
    result: np.ndarray = np.zeros(len(values), dtype=bool)
    run_length = 0
    for index, value in enumerate(values):
        run_length = run_length + 1 if value else 0
        result[index] = run_length >= consecutive
    return result


def seasonal_residual_flags(
    observed: Sequence[float] | np.ndarray,
    expected: Sequence[float] | np.ndarray,
    ratio: float,
    window: int,
) -> np.ndarray:
    """Apply a static threshold to a causal trailing seasonal-residual window."""
    if window < 1:
        raise ValueError("window must be at least one")
    actual = np.asarray(observed, dtype=float)
    baseline = np.asarray(expected, dtype=float)
    if actual.shape != baseline.shape:
        raise ValueError("observed and expected must have the same shape")
    kernel: np.ndarray = np.ones(window, dtype=float)
    actual_sum = np.convolve(actual, kernel, mode="full")[: len(actual)]
    baseline_sum = np.convolve(baseline, kernel, mode="full")[: len(baseline)]
    flags = actual_sum < ratio * np.maximum(baseline_sum, 1.0)
    flags[: min(window - 1, len(flags))] = False
    return np.asarray(flags, dtype=bool)


def standardized_residual(
    observed: np.ndarray, median: np.ndarray, lower: np.ndarray
) -> np.ndarray:
    scale = np.maximum(np.asarray(median) - np.asarray(lower), 1e-6)
    return (np.asarray(median) - np.asarray(observed)) / scale


def cusum_flags(scores: Sequence[float], drift: float = 0.25, threshold: float = 1.5) -> np.ndarray:
    cumulative = 0.0
    result: np.ndarray = np.zeros(len(scores), dtype=bool)
    for index, score in enumerate(scores):
        cumulative = max(0.0, cumulative + float(score) - drift)
        result[index] = cumulative >= threshold
        if result[index]:
            cumulative = 0.0
    return result


def ewma_flags(scores: Sequence[float], alpha: float = 0.35, threshold: float = 1.0) -> np.ndarray:
    level = 0.0
    result: np.ndarray = np.zeros(len(scores), dtype=bool)
    for index, score in enumerate(scores):
        level = max(0.0, alpha * float(score) + (1.0 - alpha) * level)
        result[index] = level >= threshold
    return result


def pelt_flags(scores: Sequence[float], penalty: float = 2.0, min_size: int = 3) -> np.ndarray:
    values = np.asarray(scores, dtype=float)
    result: np.ndarray = np.zeros(len(values), dtype=bool)
    if len(values) < 2 * min_size:
        return result
    breakpoints = (
        rpt.Pelt(model="l2", min_size=min_size).fit(values.reshape(-1, 1)).predict(pen=penalty)
    )
    for breakpoint in breakpoints[:-1]:
        result[max(0, breakpoint - 1) :] = True
    return result


def pelt_change_flags(
    scores: Sequence[float], penalty: float = 2.0, min_size: int = 3
) -> np.ndarray:
    """Return one impulse per PELT breakpoint, preserving multiple changes."""
    values = np.asarray(scores, dtype=float)
    result: np.ndarray = np.zeros(len(values), dtype=bool)
    if min_size < 1:
        raise ValueError("min_size must be at least one")
    if len(values) < 2 * min_size:
        return result
    breakpoints = (
        rpt.Pelt(model="l2", min_size=min_size).fit(values.reshape(-1, 1)).predict(pen=penalty)
    )
    for breakpoint in breakpoints[:-1]:
        result[max(0, breakpoint - 1)] = True
    return result
