"""
Scores for the evaluation table.

    Brier score, and Brier skill score against the block-by-hour climatology (the headline)
    CSI, reported with frequency bias
    birth hit rate, reported with false-alarm ratio
    bootstrap interval over test days, and a win count ("better on 11 of 14 days")

Every function takes arrays and returns numbers; scripts/evaluate.py does the looping and printing.

To write: frequency bias, hit rate and false-alarm ratio. The win count is still counted in
scripts/evaluate.py.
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


def bootstrap_bss(sse_model_by_day: np.ndarray, sse_ref_by_day: np.ndarray, n_resamples: int,
                  seed: int) -> tuple[float, float]:
    """95% bootstrap interval of the Brier skill score over days: (low, high).

    sse_model_by_day, sse_ref_by_day: (n_days,) each day's sum of squared errors, (p - y)^2 added
    up over the day's rows, for the model and for the reference forecast.
    One resample draws n_days days with replacement (whole days, because the rows of one day are
    not independent) and scores them as one data set:

        BSS = 1 - (sum of the model's squared errors) / (sum of the reference's)

    That is the ratio of the sums, not the mean of the days' own BSS: a day counts by its rows
    and its errors, so a quiet day with almost no births cannot swing the score.
    Returns the 2.5% and 97.5% points of the n_resamples scores. A resample whose reference error
    is 0 has no score and is left out; (nan, nan) if none has one.
    """
    sse_model = np.asarray(sse_model_by_day, dtype=float)
    sse_ref = np.asarray(sse_ref_by_day, dtype=float)
    n_days = len(sse_ref)
    picks = np.random.default_rng(seed).integers(0, n_days, size=(n_resamples, n_days))
    model, ref = sse_model[picks].sum(axis=1), sse_ref[picks].sum(axis=1)
    scored = ref > 0
    if not scored.any():
        return float("nan"), float("nan")
    low, high = np.percentile(1.0 - model[scored] / ref[scored], [2.5, 97.5])
    return float(low), float(high)


def csi(hits: int, misses: int, false_alarms: int) -> float:
    """Critical success index = hits / (hits + misses + false alarms)."""
    denom = hits + misses + false_alarms
    return hits / denom if denom else float("nan")
