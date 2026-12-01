"""Tests for the scores, on cases small enough to work out by hand."""
import numpy as np
import pytest
from conftest import exact_capture

from stormlattice import metrics


def test_brier_by_hand():
    p = np.array([0.0, 0.5, 1.0, 0.2])
    y = np.array([0, 1, 1, 0])
    assert metrics.brier(p, y) == pytest.approx((0 + 0.25 + 0 + 0.04) / 4)      # 0.0725
    assert metrics.brier(y, y) == 0                                             # a perfect forecast
    assert metrics.brier(np.float32([0.1, 0.1]), np.int8([1, 0])) == pytest.approx(0.41)   # (0.81 + 0.01) / 2


def test_brier_skill_by_hand():
    y = np.array([1, 0, 0, 0])
    reference = np.full(4, 0.25)                    # the base rate: Brier (0.5625 + 3 * 0.0625) / 4 = 0.1875
    better = np.array([0.5, 0.0, 0.0, 0.0])         # Brier 0.25 / 4 = 0.0625
    assert metrics.brier_skill(better, reference, y) == pytest.approx(1 - 0.0625 / 0.1875)      # 2/3
    assert metrics.brier_skill(reference, reference, y) == 0        # the reference against itself
    assert metrics.brier_skill(y, reference, y) == 1                # a perfect forecast
    assert metrics.brier_skill(1 - y, reference, y) < 0             # worse than the reference


def test_bootstrap_bss_on_three_days_by_hand():
    # Each day's own BSS against a reference error of 4: 1 - 1/4 = 0.75, 1 - 2/4 = 0.5, 1 - 6/4 = -0.5.
    # A resample of 3 days is the same day three times in 1 of 27 draws (3.7%), which is more than
    # the 2.5% cut off at each end. No mix of days scores below the worst day alone or above the
    # best day alone, so the interval runs from -0.5 to 0.75.
    low, high = metrics.bootstrap_bss([1, 2, 6], [4, 4, 4], n_resamples=1000, seed=0)
    assert low == pytest.approx(-0.5) and high == pytest.approx(0.75)
    assert metrics.bootstrap_bss([1, 2, 6], [4, 4, 4], 1000, 0) == (low, high)      # the seed fixes it
    # half the reference's error on every day: every resample scores 0.5
    assert metrics.bootstrap_bss([1, 2, 3], [2, 4, 6], 1000, 0) == pytest.approx((0.5, 0.5))
    # a reference with no error at all has no skill score
    assert np.isnan(metrics.bootstrap_bss([1, 2], [0, 0], 1000, 0)).all()


def test_bootstrap_bss_is_the_ratio_of_sums_not_the_mean_of_day_scores():
    # 99 quiet days with almost no error, each twice as bad as the reference (BSS -1), and one
    # stormy day that holds nearly all the error and is ten times better (BSS 0.9).
    # A resample of 100 days holds the stormy day with probability 1 - 0.99^100 = 63% and then
    # scores about 0.9; without it, -1. So the interval is -1 to about 0.9.
    # The mean of the days' own scores would be near -0.98 in every resample.
    model = np.array([2e-6] * 99 + [10.0])
    reference = np.array([1e-6] * 99 + [100.0])
    low, high = metrics.bootstrap_bss(model, reference, n_resamples=1000, seed=0)
    assert low == pytest.approx(-1.0) and high == pytest.approx(0.9, abs=1e-4)


def test_bootstrap_ratio_on_three_days_by_hand():
    # Births in the top 1% over all births, per day: 1/4, 2/4, 3/4. As in the BSS test, the ends of the
    # interval are the worst and the best day alone (the same day three times is 1 draw in 27).
    low, high = metrics.bootstrap_ratio([1, 2, 3], [4, 4, 4], n_resamples=1000, seed=0)
    assert low == pytest.approx(0.25) and high == pytest.approx(0.75)
    # the same draws of days as bootstrap_bss: 1 - ratio, with the ends swapped
    bss_low, bss_high = metrics.bootstrap_bss([1, 2, 3], [4, 4, 4], 1000, 0)
    assert (bss_low, bss_high) == pytest.approx((1 - high, 1 - low))
    assert np.isnan(metrics.bootstrap_ratio([0, 0], [0, 0], 1000, 0)).all()     # no births at all
    # The ratio of the sums, not the mean of the days' ratios: 99 days with 2 births each, none of
    # them in the top 1%, and one day with 1000 births, 900 of them in the top 1%. A resample with
    # the big day (63% of them) is near 0.9 / (1 + 0.2) or above; the mean of ratios would be near 0.01.
    low, high = metrics.bootstrap_ratio([0] * 99 + [900], [2] * 99 + [1000], n_resamples=1000, seed=0)
    assert low == 0 and high > 0.7


def test_score_bins_auc_and_capture_by_hand():
    bins = metrics.ScoreBins([0.0, 0.25, 0.5, 0.75, 1.0])
    bins.add(np.array([0.1, 0.3, 0.9]), np.array([0, 0, 1]))            # two days
    bins.add(np.array([0.3, 0.6]), np.array([1, 1]))
    assert bins.count.tolist() == [1, 2, 1, 1] and bins.births.tolist() == [0, 1, 1, 1]
    # 3 births x 2 no-births = 6 pairs. The birth at 0.3 beats 0.1 and ties with the other 0.3: 1.5.
    # The births at 0.6 and 0.9 beat both no-births: 2 each. (1.5 + 2 + 2) / 6
    assert metrics.auc(bins) == pytest.approx(5.5 / 6)
    # top 20% = 1 row: the bin from 0.75, with 1 of the 3 births
    assert metrics.capture(bins, 0.2) == (pytest.approx(1 / 3), pytest.approx(0.75))
    # top 40% = 2 rows: the two highest bins, down to 0.5
    assert metrics.capture(bins, 0.4) == (pytest.approx(2 / 3), pytest.approx(0.5))
    # top 50% = 2.5 rows: half a row more, a quarter of the bin 0.25-0.5 (2 rows, 1 birth)
    assert metrics.capture(bins, 0.5) == (pytest.approx(2.25 / 3), pytest.approx(0.5 - 0.25 * 0.25))
    assert metrics.top_weights(bins, 0.5).tolist() == [0, 0.25, 1, 1]
    assert metrics.capture(bins, 1.0)[0] == 1.0

    # values outside the edges go to the end bins; a value on an edge belongs to the bin it opens
    ends = metrics.ScoreBins([0.2, 0.4, 0.6])
    ends.add(np.array([0.0, 0.6, 0.99]), np.array([0, 1, 1]))
    assert ends.count.tolist() == [1, 2]
    ends.add(np.array([0.2, 0.4]), np.array([0, 1]))
    assert ends.count.tolist() == [2, 3] and ends.births.tolist() == [0, 3]
    # one probability for every row is one bin
    flat = metrics.ScoreBins(metrics.score_edges(np.full(100, 0.003)))
    flat.add(np.full(1000, 0.003), np.arange(1000) < 5)
    assert metrics.auc(flat) == 0.5 and metrics.capture(flat, 0.01)[0] == pytest.approx(0.01)   # no skill
    assert np.isnan(metrics.auc(metrics.ScoreBins([0.0, 1.0])))                                 # no rows


def streamed(p, y, rng):
    """ScoreBins as scripts/evaluate.py fills them: edges from a 1% sample, rows added in 10 chunks."""
    bins = metrics.ScoreBins(metrics.score_edges(p[rng.random(len(p)) < 0.01]))
    for part_p, part_y in zip(np.array_split(p, 10), np.array_split(y, 10)):
        bins.add(part_p, part_y)
    return bins


def test_streamed_auc_and_capture_match_a_full_sort_on_two_million_rows():
    from sklearn.metrics import roc_auc_score

    # a model-like forecast: births are rare (about 0.4% of rows) and likelier where the forecast is high
    rng = np.random.default_rng(0)
    n = 2_000_000
    p = (1 / (1 + np.exp(-(rng.normal(size=n) * 1.5 - 7)))).astype(np.float32)
    y = (rng.random(n) < p).astype(np.int8)
    bins = streamed(p, y, rng)
    assert bins.count.sum() == n and bins.births.sum() == y.sum() > 5000
    assert metrics.auc(bins) == pytest.approx(roc_auc_score(y, p), abs=0.002)
    for top in (0.01, 0.05):
        share, threshold = metrics.capture(bins, top)
        assert share == pytest.approx(exact_capture(p, y, top), abs=0.002)      # 0.2 percentage points
        assert (p >= threshold).mean() == pytest.approx(top, rel=0.02)          # the boundary probability
    assert metrics.capture(bins, 0.01)[0] > 5 * 0.01                    # far above a forecast with no skill


def test_streamed_auc_and_capture_with_heavily_tied_scores():
    from sklearn.metrics import roc_auc_score

    # a climatology-like forecast: 300 different probabilities; 60% of the rows share the lowest one
    rng = np.random.default_rng(1)
    n = 2_000_000
    levels = np.sort(rng.uniform(0.0005, 0.02, size=300)).astype(np.float32)
    weights = np.r_[0.6, np.full(299, 0.4 / 299)]
    p = levels[rng.choice(300, size=n, p=weights)]
    y = (rng.random(n) < p).astype(np.int8)
    bins = streamed(p, y, rng)
    assert (bins.count > 0).sum() <= 300            # at most one filled bin per probability
    assert metrics.auc(bins) == pytest.approx(roc_auc_score(y, p), abs=0.002)
    for top in (0.01, 0.05, 0.5):       # 0.5 cuts through the 60% of rows that share one probability
        assert metrics.capture(bins, top)[0] == pytest.approx(exact_capture(p, y, top), abs=0.002)


def test_csi():
    assert metrics.csi(hits=3, misses=1, false_alarms=1) == 0.6
    assert np.isnan(metrics.csi(0, 0, 0))
