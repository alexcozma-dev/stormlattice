"""Tests for the birth model pieces on small synthetic rows: classifier, calibrator, climatology."""
import json

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from stormlattice import birth_model
from stormlattice.birth_model import Calibrator, Climatology

PARAMS = {"max_depth": 3, "learning_rate": 0.2, "n_estimators": 200, "early_stopping_rounds": 10,
          "min_child_weight": 1, "subsample": 0.8, "colsample_bytree": 0.8, "device": "cpu"}


def planted_rows(n, seed):
    """n rows of 4 features where only feature 2 matters: births are likelier where it is high.

    Returns X (with some NaN), y and weights (1 for births, 5 for the rest, as after thinning).
    """
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 4)).astype(np.float32)
    y = (rng.random(n) < 1 / (1 + np.exp(-(4 * x[:, 2] - 4)))).astype(np.int8)
    x[rng.random((n, 4)) < 0.02] = np.nan                   # unknown values must be accepted
    return x, y, np.where(y == 1, 1.0, 5.0).astype(np.float32)


def test_train_birth_model_learns_a_planted_signal():
    booster = birth_model.train_birth_model(*planted_rows(6000, 0), *planted_rows(2000, 1), PARAMS)
    x, y, _ = planted_rows(4000, 2)                         # rows it has never seen
    p = birth_model.predict_birth(booster, x)
    assert p.shape == (4000,) and p.dtype == np.float32 and np.all((p >= 0) & (p <= 1))
    assert roc_auc_score(y, p) > 0.9
    assert booster.num_boosted_rounds() < 200               # stopped early, and cut back to the best tree
    assert json.loads(booster.save_config())["learner"]["generic_param"]["device"] == "cpu"
    gain = booster.get_score(importance_type="gain")
    assert max(gain, key=gain.get) == "f2"                  # the planted feature carries the gain


def raw_and_labels(n, seed):
    """Raw probabilities that are too high: the true birth chance is p squared."""
    rng = np.random.default_rng(seed)
    p = rng.random(n)
    return p, (rng.random(n) < p ** 2).astype(np.int8)


def test_calibrator_is_monotone_and_corrects_the_bias():
    p, y = raw_and_labels(50000, 0)
    cal = Calibrator.fit(p, y, 50)
    grid = np.linspace(-0.5, 1.5, 401)                      # also outside 0..1: clipped, not extrapolated
    out = cal.predict(grid)
    assert np.all(np.diff(out) >= 0) and out.min() >= 0 and out.max() <= 1
    assert np.all(np.diff(cal.x) > 0) and np.all(np.diff(cal.y) >= 0)
    assert cal.predict(np.array([0.5]))[0] == pytest.approx(0.25, abs=0.03)     # 0.5 squared
    assert cal.predict(np.array([0.9]))[0] == pytest.approx(0.81, abs=0.03)


def test_streaming_fit_equals_the_fit_from_all_rows():
    p, y = raw_and_labels(20000, 1)
    bins = birth_model.empty_bins(birth_model.quantile_edges(p, 40))
    for part in np.array_split(np.arange(len(p)), 7):       # seven "days"
        birth_model.add_to_bins(bins, p[part], y[part])
    assert bins.count.sum() == 20000 and len(bins.count) == 40
    grid = np.linspace(0, 1, 1001)
    np.testing.assert_allclose(Calibrator.fit_streaming(bins).predict(grid),
                               Calibrator.fit(p, y, 40).predict(grid), atol=1e-6)


def test_calibrator_with_one_raw_value_predicts_the_birth_share():
    cal = Calibrator.fit(np.full(100, 0.3), np.arange(100) < 20, 10)       # a model with no splits
    assert cal.predict(np.array([0.0, 0.3, 0.9])).tolist() == pytest.approx([0.2, 0.2, 0.2])


def test_calibrator_npz_round_trip(tmp_path):
    cal = Calibrator.fit(*raw_and_labels(5000, 2), 20)
    cal.to_npz(tmp_path / "calibration.npz")
    with np.load(tmp_path / "calibration.npz", allow_pickle=False) as f:
        assert sorted(f.files) == ["x", "y"]
    again = Calibrator.from_npz(tmp_path / "calibration.npz")
    grid = np.linspace(0, 1, 101)
    np.testing.assert_array_equal(again.predict(grid), cal.predict(grid))


def test_calibrator_npz_keeps_the_bins_for_a_reliability_diagram(tmp_path):
    # edges 0, 0.5, 1, 2: two rows in the first bin, one in the second, none in the third
    bins = birth_model.empty_bins(np.array([0.0, 0.5, 1.0, 2.0]))
    birth_model.add_to_bins(bins, np.array([0.1, 0.3, 0.8]), np.array([0, 1, 1]))
    cal = Calibrator.fit_streaming(bins)
    cal.to_npz(tmp_path / "calibration.npz", bins)
    with np.load(tmp_path / "calibration.npz", allow_pickle=False) as f:
        assert sorted(f.files) == ["bin_birth_share", "bin_count", "bin_edges", "bin_mean_raw", "x", "y"]
        assert f["bin_edges"].tolist() == [0.0, 0.5, 1.0, 2.0] and f["bin_count"].tolist() == [2, 1, 0]
        np.testing.assert_allclose(f["bin_mean_raw"], [0.2, 0.8, np.nan])       # no rows: NaN, not 0
        np.testing.assert_allclose(f["bin_birth_share"], [0.5, 1.0, np.nan])
    again = Calibrator.from_npz(tmp_path / "calibration.npz")                  # reads x, y only
    np.testing.assert_array_equal(again.x, cal.x)
    np.testing.assert_array_equal(again.y, cal.y)


def test_target_hour_crosses_midnight_utc():
    # a storm day begins at 10:00 UTC; slot 83 is the 23:50 mark, slot 84 the 00:00 mark
    hours = birth_model.target_hour(np.int16([0, 83, 83, 84, 143]), np.int16([10, 0, 10, 60, 60]), 10, 10)
    assert hours.tolist() == [10, 23, 0, 1, 10]             # 10:10, 23:50, 00:00, 01:00, 10:50 next day


def test_climatology_prior_and_many_rows():
    # hour 17: block (0, 0) has 1000 rows with 100 births, block (0, 1) has 10 rows with 5 births,
    # block (1, 1) has no rows. Domain rate for hour 17: 105 / 1010.
    block_row = np.zeros(1010, dtype=np.int16)
    block_col = np.r_[np.zeros(1000), np.ones(10)].astype(np.int16)
    hour = np.full(1010, 17)
    y = np.r_[np.arange(1000) < 100, np.arange(10) < 5].astype(np.int8)
    clim = Climatology.fit(block_row, block_col, hour, y, np.ones(1010), (2, 2), prior_rows=100)
    hour_rate = 105 / 1010
    assert clim.hour_rate[17] == pytest.approx(hour_rate)
    assert clim.predict(1, 1, 17) == pytest.approx(hour_rate)                       # no rows: the prior
    assert clim.predict(0, 0, 17) == pytest.approx((100 + 100 * hour_rate) / 1100)  # 0.1004: its own 0.1
    assert clim.predict(0, 1, 17) == pytest.approx((5 + 100 * hour_rate) / 110)     # 0.14: pulled from 0.5
    assert clim.hour_rate[3] == pytest.approx(hour_rate)    # an hour with no rows: the overall rate
    rows = clim.predict(np.array([0, 0, 1]), np.array([0, 1, 1]), np.array([17, 17, 17]))
    assert rows.shape == (3,) and rows[0] == clim.rate[17, 0, 0]


def test_climatology_uses_the_weights_and_survives_npz(tmp_path):
    # one birth (weight 1) and one kept no-birth row standing for 50 (weight 50): rate 1 / 51
    clim = Climatology.fit(np.zeros(2, int), np.zeros(2, int), np.array([12, 12]), np.array([1, 0]),
                           np.array([1.0, 50.0]), (1, 1), prior_rows=0)
    assert clim.predict(0, 0, 12) == pytest.approx(1 / 51)
    assert clim.predict(0, 0, 5) == pytest.approx(1 / 51)   # no rows, no prior rows: the hour's rate
    clim.to_npz(tmp_path / "climatology.npz")
    again = Climatology.from_npz(tmp_path / "climatology.npz")
    np.testing.assert_array_equal(again.rate, clim.rate)
    np.testing.assert_array_equal(again.hour_rate, clim.hour_rate)
