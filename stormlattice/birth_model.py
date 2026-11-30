"""Step 5: XGBoost birth model, calibration, climatology, and probability <-> rate conversion.

Birth model: unit = one 0.08 deg block (about 8 km) at one issue time t0 and one lead time L;
target = a birth in that block in the window [t0+L, t0+L+10 min]. Labels come from the grid
labels (no tracking). Storm deaths come from the survival table, not from a model.

Rules that make or break it:
    1. Split train/validation/test by whole storm days, never by frames.
    2. Handle class imbalance (births are rare), then recalibrate.
    3. Calibrate with isotonic regression on complete (not downsampled) validation days;
       check a reliability diagram.

What is here:
    train_birth_model, predict_birth   the classifier: features of one row -> raw birth probability
    Calibrator                         raw probability -> calibrated probability (isotonic)
    Climatology                        the reference forecast: birth rate per block and UTC hour
    probability_to_rate, rate_to_probability

Every probability is per row: one block, one issue time, one lead. scripts/train_birth.py does the
file reading, the looping over days and the report.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import xgboost
from sklearn.isotonic import IsotonicRegression


def probability_to_rate(p: np.ndarray, dt_train_min: float) -> np.ndarray:
    """Per-minute rate from a per-step probability, assuming Poisson events within a step.

        lambda = -ln(1 - p) / dt_train
    """
    p = np.clip(p, 0.0, 1.0 - 1e-12)
    return -np.log1p(-p) / dt_train_min


def rate_to_probability(rate: np.ndarray, dt_min: float) -> np.ndarray:
    """Per-step probability from a per-minute rate: p = 1 - exp(-lambda dt)."""
    return -np.expm1(-np.asarray(rate) * dt_min)


# --- The classifier ---

def train_birth_model(X, y, w, X_es, y_es, w_es, params: dict, log_every: int = 0) -> xgboost.Booster:
    """Fit the birth classifier and return it cut back to its best iteration.

    X: (n, F) float32 features, NaN = unknown. y: (n,) 1 = birth, 0 = no birth. w: (n,) row weights.
    X_es, y_es, w_es: the same for the early-stopping rows, which come from other storm days.
    params: max_depth, learning_rate, n_estimators, early_stopping_rounds, min_child_weight,
    subsample, colsample_bytree, device (the birth_model section of settings.yaml).
    log_every: print the early-stopping loss every this many trees (0 = never).

    Trees are added until the weighted log-loss on the early-stopping rows has not improved for
    early_stopping_rounds trees, or n_estimators is reached. The trees after the best one are
    dropped, so booster.num_boosted_rounds() is the number of trees that count. Whatever device
    it was trained on, the returned booster predicts on the CPU.
    """
    # QuantileDMatrix stores each feature as up to 256 bin numbers, which is all the "hist" tree
    # method reads: about a quarter of the memory of the float table. The early-stopping rows must
    # be cut with the same bin edges, hence ref=.
    fit_rows = xgboost.QuantileDMatrix(X, label=y, weight=w, missing=np.nan)
    es_rows = xgboost.QuantileDMatrix(X_es, label=y_es, weight=w_es, missing=np.nan, ref=fit_rows)
    booster = xgboost.train(
        {"objective": "binary:logistic", "eval_metric": "logloss", "tree_method": "hist",
         "max_depth": params["max_depth"], "learning_rate": params["learning_rate"],
         "min_child_weight": params["min_child_weight"], "subsample": params["subsample"],
         "colsample_bytree": params["colsample_bytree"], "device": params["device"], "seed": 0},
        fit_rows, num_boost_round=params["n_estimators"], evals=[(es_rows, "early_stop")],
        early_stopping_rounds=params["early_stopping_rounds"], verbose_eval=log_every or False)
    best = booster[: booster.best_iteration + 1]
    # Predictions are made from NumPy tables in host memory. A booster left on "cuda" would warn
    # about the device mismatch and copy every table to the GPU and back, so after training on
    # a GPU the model is switched to the CPU. On a CPU run this changes nothing.
    best.set_param({"device": "cpu"})
    return best


def predict_birth(booster: xgboost.Booster, X: np.ndarray) -> np.ndarray:
    """Raw (uncalibrated) birth probability for every row of X: (n,) float32. NaN in X = unknown."""
    return np.asarray(booster.inplace_predict(X, missing=np.nan), dtype=np.float32)


# --- Calibration: raw probability -> probability that is right on average ---

def quantile_edges(p: np.ndarray, n_bins: int) -> np.ndarray:
    """Edges of at most n_bins bins that each hold about the same number of the values in p.

    Increasing and without repeats, so there are fewer bins when many values are equal.
    """
    return np.unique(np.quantile(p, np.linspace(0.0, 1.0, n_bins + 1)))


@dataclass
class CalibrationBins:
    """Running sums per bin of raw probability; add rows with add_to_bins, a day at a time."""

    edges: np.ndarray       # (n + 1,) increasing; values outside go to the first or the last bin
    count: np.ndarray       # (n,) rows in each bin
    sum_p: np.ndarray       # (n,) sum of their raw probabilities
    sum_y: np.ndarray       # (n,) sum of their labels = births


def empty_bins(edges: np.ndarray) -> CalibrationBins:
    """Bins with the given edges and nothing in them yet."""
    n = max(len(edges) - 1, 1)                  # one edge only (every p equal): a single bin
    return CalibrationBins(np.asarray(edges, dtype=float), np.zeros(n), np.zeros(n), np.zeros(n))


def add_to_bins(bins: CalibrationBins, p: np.ndarray, y: np.ndarray) -> None:
    """Add rows (raw probability p, label y) to the running sums of `bins`, in place."""
    n = len(bins.count)
    index = np.searchsorted(bins.edges[1:-1], p, side="right")      # 0 .. n - 1
    bins.count += np.bincount(index, minlength=n)
    bins.sum_p += np.bincount(index, weights=p, minlength=n)
    bins.sum_y += np.bincount(index, weights=y, minlength=n)


@dataclass
class Calibrator:
    """Maps a raw model probability to a calibrated one: straight lines between the points (x, y).

    x increases and y never decreases, so a higher raw probability never gets a lower calibrated one.
    """

    x: np.ndarray           # (m,) raw probabilities, increasing
    y: np.ndarray           # (m,) calibrated probabilities, 0..1, non-decreasing

    @classmethod
    def fit_streaming(cls, bins: CalibrationBins) -> Calibrator:
        """Fit from sums that were added up bin by bin (empty_bins, add_to_bins).

        Each bin with rows gives one point: its mean raw probability and its share of births.
        Isotonic regression, weighted by the bins' row counts, then makes the points non-decreasing.
        This is the path for data too large for memory: the bin edges are fixed first, from a
        sample, and the rows are then added a day at a time. Edges from a sample give bins that
        hold only about the same number of rows; that changes where the points sit, not what a
        point means.
        """
        filled = bins.count > 0
        mean_p, birth_share = bins.sum_p[filled] / bins.count[filled], bins.sum_y[filled] / bins.count[filled]
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(mean_p, birth_share, sample_weight=bins.count[filled])
        return cls(np.asarray(iso.X_thresholds_, dtype=float), np.asarray(iso.y_thresholds_, dtype=float))

    @classmethod
    def fit(cls, p: np.ndarray, y: np.ndarray, n_bins: int) -> Calibrator:
        """Fit from all rows at once: quantile bins of p, then as fit_streaming."""
        bins = empty_bins(quantile_edges(p, n_bins))
        add_to_bins(bins, p, y)
        return cls.fit_streaming(bins)

    def predict(self, p: np.ndarray) -> np.ndarray:
        """Calibrated probability for each raw probability. Outside the fitted range the end value is used."""
        return np.interp(p, self.x, self.y)

    def to_npz(self, path: Path, bins: CalibrationBins | None = None) -> None:
        """Save the points x, y. Plain arrays, no pickle.

        With `bins`, the bins the calibrator was fitted from are saved next to them, for a
        reliability diagram: bin_edges, bin_count, bin_mean_raw (the mean raw probability of the
        bin's rows) and bin_birth_share (the share of those rows that were births); the last two
        are NaN for a bin with no rows. They describe the RAW model on the rows that were binned.
        If those rows took no part in training, as the validation days in scripts/train_birth.py,
        this is the out-of-sample reliability of the raw model. It says nothing about the
        calibrated output.
        """
        if bins is None:
            np.savez(path, x=self.x, y=self.y)
            return
        empty = np.full(len(bins.count), np.nan)
        filled = bins.count > 0
        np.savez(path, x=self.x, y=self.y, bin_edges=bins.edges, bin_count=bins.count,
                 bin_mean_raw=np.divide(bins.sum_p, bins.count, out=empty.copy(), where=filled),
                 bin_birth_share=np.divide(bins.sum_y, bins.count, out=empty.copy(), where=filled))

    @classmethod
    def from_npz(cls, path: Path) -> Calibrator:
        """Load the points x, y. Saved bins, if any, are not read."""
        with np.load(path) as f:
            return cls(f["x"], f["y"])


# --- Climatology: the reference forecast the model has to beat ---

def target_hour(t0_slot, lead_min, start_hour_utc: int, cadence_min: int) -> np.ndarray:
    """UTC hour (0..23) of the target time of each row: the slot's 10-minute mark plus the lead.

    t0_slot: slot index in the storm day, which begins at start_hour_utc. lead_min: lead in minutes.
    """
    minutes = (start_hour_utc * 60 + np.asarray(t0_slot, dtype=np.int64) * cadence_min
               + np.asarray(lead_min, dtype=np.int64))
    return (minutes // 60) % 24


@dataclass
class Climatology:
    """Birth probability per block and UTC hour of the target time, from the train days alone."""

    rate: np.ndarray        # (24, by, bx) probability of a birth for one row in that block and hour
    hour_rate: np.ndarray   # (24,) the same over the whole domain: what a block with no data gets

    @classmethod
    def fit(cls, block_row, block_col, hour, y, w, shape: tuple[int, int], prior_rows: float) -> Climatology:
        """Weighted birth rate per (hour, block), pulled toward the domain rate of that hour.

            rate = (sum of w * y + prior_rows * hour_rate) / (sum of w + prior_rows)

        One block in one hour has few births, so its own rate is noisy. The prior acts like
        prior_rows extra rows at the domain-wide rate for that hour: a block with no rows gets
        exactly hour_rate, a block with many rows keeps its own rate.
        block_row, block_col, hour, y, w: one entry per row. shape: (by, bx).
        An hour with no rows at all gets the overall rate of all hours.
        """
        y, w = np.asarray(y, dtype=float), np.asarray(w, dtype=float)
        n_by, n_bx = shape
        # one number per (hour, block), so that one bincount adds up every cell
        cell = np.ravel_multi_index((hour, block_row, block_col), (24, n_by, n_bx))
        births = np.bincount(cell, weights=w * y, minlength=24 * n_by * n_bx).reshape(24, n_by, n_bx)
        rows = np.bincount(cell, weights=w, minlength=24 * n_by * n_bx).reshape(24, n_by, n_bx)
        hour_births, hour_rows = births.sum(axis=(1, 2)), rows.sum(axis=(1, 2))
        overall = hour_births.sum() / hour_rows.sum()
        hour_rate = np.divide(hour_births, hour_rows, out=np.full(24, overall), where=hour_rows > 0)
        prior = np.broadcast_to(hour_rate[:, None, None], rows.shape)
        # where there are no rows and no prior rows either, 0 / 0: the block gets hour_rate
        rate = np.divide(births + prior_rows * prior, rows + prior_rows, out=prior.copy(),
                         where=rows + prior_rows > 0)
        return cls(rate, hour_rate)

    def predict(self, block_row, block_col, hour) -> np.ndarray:
        """The climatological birth probability of each row."""
        return self.rate[hour, block_row, block_col]

    def to_npz(self, path: Path) -> None:
        """Save the two tables. Plain arrays, no pickle."""
        np.savez_compressed(path, rate=self.rate, hour_rate=self.hour_rate)

    @classmethod
    def from_npz(cls, path: Path) -> Climatology:
        with np.load(path) as f:
            return cls(f["rate"], f["hour_rate"])
