"""
Scores for the evaluation table.

    Brier score, and Brier skill score against the block-by-hour climatology
    ROC AUC, and capture: the share of births in the top 1% (or 5%) of rows by forecast (the headline)
    CSI, reported with frequency bias
    birth hit rate, reported with false-alarm ratio
    bootstrap interval over test days, and a win count ("better on 11 of 14 days")

Every function takes arrays and returns numbers; scripts/evaluate.py does the looping and printing.

AUC and capture need the rows in order of their forecast. 100 million rows cannot be sorted in
memory, so they are counted into ScoreBins: many narrow bins of forecast probability, filled a day
at a time. Rows in one bin count as equal, which is exact for rows that share a probability and
off by less than the width of one bin (1 / 20000 of the rows) otherwise.

To write: frequency bias, hit rate and false-alarm ratio. The win count is still counted in
scripts/evaluate.py.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

SCORE_BINS = 20000      # bins of about equal row count for ScoreBins: each holds 0.005% of the rows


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


def bootstrap_ratio(num_by_day: np.ndarray, den_by_day: np.ndarray, n_resamples: int,
                    seed: int) -> tuple[float, float]:
    """95% bootstrap interval over days of a ratio of sums, (sum of num) / (sum of den): (low, high).

    num_by_day, den_by_day: (n_days,) each day's part of the numerator and of the denominator, such
    as its births in the top 1% of rows and all its births. One resample draws n_days days with
    replacement and divides the sums, as in bootstrap_bss: whole days, and the ratio of the sums,
    not the mean of the days' ratios. Returns the 2.5% and 97.5% points of the n_resamples ratios.
    A resample whose denominator is 0 is left out; (nan, nan) if none has one.
    """
    num, den = np.asarray(num_by_day, dtype=float), np.asarray(den_by_day, dtype=float)
    n_days = len(den)
    picks = np.random.default_rng(seed).integers(0, n_days, size=(n_resamples, n_days))
    top, bottom = num[picks].sum(axis=1), den[picks].sum(axis=1)
    scored = bottom > 0
    if not scored.any():
        return float("nan"), float("nan")
    low, high = np.percentile(top[scored] / bottom[scored], [2.5, 97.5])
    return float(low), float(high)


# --- Ranking scores from streamed rows: ROC AUC and capture ---

def score_edges(sample: np.ndarray, n_bins: int = SCORE_BINS) -> np.ndarray:
    """Edges for ScoreBins: at most n_bins bins, each with about the same number of the values in `sample`.

    Increasing and without repeats, so a probability shared by many rows becomes one edge and
    there are fewer bins. `sample` is a random sample of the forecast probabilities (scripts/evaluate.py
    takes 1% of the rows in a first pass).
    """
    return np.unique(np.quantile(sample, np.linspace(0.0, 1.0, n_bins + 1)))


@dataclass
class ScoreBins:
    """Rows and births counted per bin of forecast probability; add rows with add(), a day at a time.

    Bin i holds edges[i] <= p < edges[i + 1]. Values below the first edge go to the first bin,
    values at or above the last edge to the last. ScoreBins(edges) starts empty.
    """

    edges: np.ndarray                           # (n + 1,) increasing
    count: np.ndarray = field(init=False)       # (n,) rows in each bin
    births: np.ndarray = field(init=False)      # (n,) of them, the rows with a birth

    def __post_init__(self):
        self.edges = np.asarray(self.edges, dtype=float)
        n = max(len(self.edges) - 1, 1)         # one edge only (every p equal): a single bin
        self.count, self.births = np.zeros(n), np.zeros(n)

    def add(self, p: np.ndarray, y: np.ndarray) -> None:
        """Count rows (forecast probability p, outcome y = 1 or 0) into their bins, in place."""
        n = len(self.count)
        index = np.searchsorted(self.edges[1:-1], p, side="right")      # 0 .. n - 1
        self.count += np.bincount(index, minlength=n)
        self.births += np.bincount(index, weights=y, minlength=n)


def auc(bins: ScoreBins) -> float:
    """ROC AUC from binned rows: the chance that a birth row has a higher forecast than a no-birth row.

        P(birth in a higher bin) + 0.5 * P(same bin)

    over all pairs of one birth row and one no-birth row. 1 = every birth ranked above every
    no-birth, 0.5 = no better than chance. nan if there is no birth or no no-birth row.
    """
    births, others = bins.births, bins.count - bins.births
    if births.sum() == 0 or others.sum() == 0:
        return float("nan")
    lower = np.cumsum(others) - others          # no-birth rows in the bins below each bin
    return float((births * (lower + 0.5 * others)).sum() / (births.sum() * others.sum()))


def top_weights(bins: ScoreBins, top_fraction: float) -> np.ndarray:
    """The share of each bin's rows that are among the top_fraction of all rows by forecast: (n,) 0..1.

    1 for the bins above the boundary, 0 below it. The bin that the boundary cuts through gets the
    share of its rows that is still needed, so its rows count as evenly spread (and, where they
    share one probability, as taken in random order).
    """
    count = bins.count[::-1]                    # from the highest bin down
    wanted = top_fraction * count.sum()
    above = np.cumsum(count) - count            # rows in the bins above each bin
    weights = np.clip(np.divide(wanted - above, count, out=np.zeros(len(count)), where=count > 0), 0.0, 1.0)
    return weights[::-1]


def capture(bins: ScoreBins, top_fraction: float) -> tuple[float, float]:
    """(share of all births that lie in the top_fraction of rows by forecast, the boundary probability).

    0.2 with top_fraction 0.01 says: the 1% of rows with the highest forecast held 20% of the
    births. A forecast with no skill gets top_fraction. The boundary probability is read off the
    boundary bin's edges, by the share of the bin that is taken. Share is nan if there is no birth.
    """
    weights = top_weights(bins, top_fraction)
    births = bins.births.sum()
    share = float((weights * bins.births).sum() / births) if births else float("nan")
    if len(bins.edges) < 2:
        return share, float(bins.edges[0]) if len(bins.edges) else float("nan")
    taken = np.flatnonzero(weights > 0)
    low = taken[0] if len(taken) else len(weights) - 1          # the lowest bin with a row in the top
    threshold = bins.edges[low + 1] - weights[low] * (bins.edges[low + 1] - bins.edges[low])
    return share, float(threshold)


def csi(hits: int, misses: int, false_alarms: int) -> float:
    """Critical success index = hits / (hits + misses + false alarms)."""
    denom = hits + misses + false_alarms
    return hits / denom if denom else float("nan")
