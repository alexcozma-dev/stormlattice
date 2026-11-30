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


def test_csi():
    assert metrics.csi(hits=3, misses=1, false_alarms=1) == 0.6
    assert np.isnan(metrics.csi(0, 0, 0))
