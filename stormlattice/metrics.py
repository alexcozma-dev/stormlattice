"""
Scores for the evaluation table.

    Brier score, and Brier skill score against the block-by-hour climatology (the headline)
    CSI, reported with frequency bias
    birth hit rate, reported with false-alarm ratio
    bootstrap interval over test days, and a win count ("better on 11 of 14 days")

Every function takes arrays and returns numbers; scripts/evaluate.py does the looping and printing.

To write: frequency bias, hit rate and false-alarm ratio, the bootstrap interval, the win count.
"""

from __future__ import annotations

import numpy as np


def brier(p: np.ndarray, y: np.ndarray) -> float:
    """Brier score: the mean of (p - y)^2 over all rows. 0 is perfect; lower is better.

    p: forecast probabilities, y: what happened (1 or 0), same shape.
    """
    return float(np.mean((np.asarray(p, dtype=float) - np.asarray(y, dtype=float)) ** 2))


def brier_skill(p: np.ndarray, p_ref: np.ndarray, y: np.ndarray) -> float:
    """Brier skill score of p against the reference forecast p_ref: 1 - brier(p) / brier(p_ref).

    1 is perfect, 0 is no better than the reference, below 0 is worse.
    """
    return 1.0 - brier(p, y) / brier(p_ref, y)


def csi(hits: int, misses: int, false_alarms: int) -> float:
    """Critical success index = hits / (hits + misses + false alarms)."""
    denom = hits + misses + false_alarms
    return hits / denom if denom else float("nan")
