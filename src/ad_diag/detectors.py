from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import ruptures as rpt


def interval_violation(observed: np.ndarray, lower: np.ndarray) -> np.ndarray:
    return np.asarray(observed < lower, dtype=bool)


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
        level = alpha * float(score) + (1.0 - alpha) * level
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
