"""Tests for the scores, on cases small enough to work out by hand."""
import numpy as np
import pytest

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


def test_csi():
    assert metrics.csi(hits=3, misses=1, false_alarms=1) == 0.6
    assert np.isnan(metrics.csi(0, 0, 0))
