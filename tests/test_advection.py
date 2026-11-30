"""Tests for advection on synthetic frames: one Gaussian blob on a clear-air background."""
from functools import partial

import numpy as np
import pytest

from stormlattice import advection, labels, storms

NY, NX = 60, 80     # 15 x 20 blocks

# One blob gives LK only a few motion vectors, too few for the covariance in pysteps's outlier
# check (np.cov in pysteps.utils.cleansing), and that one call warns three times. Real frames have
# many vectors. Only these three messages are ignored, not RuntimeWarning in general.
pytestmark = [
    pytest.mark.filterwarnings("ignore:Degrees of freedom <= 0 for slice:RuntimeWarning"),
    pytest.mark.filterwarnings("ignore:divide by zero encountered in divide:RuntimeWarning"),
    pytest.mark.filterwarnings("ignore:invalid value encountered in multiply:RuntimeWarning"),
]


def blob(row, col):
    """One (NY, NX) frame: clear air (-32 dBZ) with a Gaussian echo peaking at 50 dBZ at (row, col).

    It is at or above 35 dBZ within 3.8 cells of the centre: a storm of 45 cells.
    """
    r, c = np.mgrid[0:NY, 0:NX]
    return -32.0 + 82.0 * np.exp(-((r - row) ** 2 + (c - col) ** 2) / (2 * 6.0 ** 2))


def moving_blob(n_frames, row, col, rows_per_frame, cols_per_frame):
    """(n_frames, NY, NX): the blob starts at (row, col) and moves the same amount every frame."""
    return np.stack([blob(row + rows_per_frame * i, col + cols_per_frame * i) for i in range(n_frames)])


def motion_in_storm(motion, frame):
    """Median motion over the storm cells (>= 35 dBZ) of `frame`: (along columns, along rows)."""
    inside = storms.storm_mask(frame, 35.0)
    return np.median(motion[0][inside]), np.median(motion[1][inside])


def test_motion_of_blob_moving_along_columns():
    frames = moving_blob(3, 30, 30, 0, 2)                   # 2 columns per frame, eastward
    motion = advection.motion_field(frames)
    assert motion.shape == (2, NY, NX) and motion.dtype == np.float32
    u, v = motion_in_storm(motion, frames[-1])
    assert abs(u - 2) <= 0.3 and abs(v) <= 0.3


def test_motion_of_blob_moving_along_rows():
    frames = moving_blob(3, 20, 40, 2, 0)                   # 2 rows per frame: southward, row 0 is north
    frames[:, :10, :10] = np.nan                            # a corner with no radar coverage
    u, v = motion_in_storm(advection.motion_field(frames), frames[-1])
    assert abs(u) <= 0.3 and abs(v - 2) <= 0.3              # [1] is the row direction, positive = south
    assert np.isnan(frames[:, :10, :10]).all()              # the input was not floored in place


def test_static_blob_does_not_move():
    u, v = motion_in_storm(advection.motion_field(moving_blob(3, 30, 40, 0, 0)), blob(30, 40))
    assert abs(u) <= 0.1 and abs(v) <= 0.1


def test_no_echoes_gives_exactly_zero_motion():
    frames = np.full((3, NY, NX), -32.0)                    # clear air ...
    frames[:, :, :20] = np.nan                              # ... and a strip with no coverage
    frames[1, 5, 50] = 9.0                                  # weak echo below MOTION_FLOOR_DBZ
    motion = advection.motion_field(frames)
    assert motion.shape == (2, NY, NX) and motion.dtype == np.float32
    assert not motion.any()


def test_extrapolate_moves_the_peak_and_marks_inflow_nan():
    field = blob(30, 20)
    field[10, 40] = np.nan                                  # one cell with no coverage
    motion = np.zeros((2, NY, NX), dtype=np.float32)
    motion[0] = 1.5                                         # 1.5 columns per frame, eastward
    out = advection.extrapolate(field, motion, 4)
    assert out.shape == (4, NY, NX) and out.dtype == np.float32
    row, col = np.unravel_index(np.nanargmax(out[3]), (NY, NX))
    assert row == 30 and abs(col - 26) <= 1                 # 4 steps x 1.5 = 6 columns east of 20
    assert np.isnan(out[3][:, :6]).all()                    # these cells came from west of the domain
    assert np.isfinite(out[3][30, 6:]).all()                # the rest of the blob's row is known
    assert np.isnan(out[3][10, 46])                         # the NaN cell moved with the flow


def test_advected_storm_masks_keep_the_storm_area():
    history = moving_blob(3, 30, 20, 0, 2)                  # the blob is at column 24 in history[-1]
    masks = advection.advected_storm_masks(history, 4, threshold_dbz=35.0)
    assert masks.shape == (4, NY, NX) and masks.dtype == bool
    # the blob stays on the same rows, so the ratio of cell counts is the ratio of areas
    cells_t0 = storms.storm_mask(history[-1], 35.0).sum()
    assert abs(masks[3].sum() / cells_t0 - 1) <= 0.15
    assert abs(np.nonzero(masks[3])[1].mean() - 32) <= 1    # 4 steps x 2 columns east of 24


def persistence(history, n_steps):
    """The forecast with no motion: the t0 storm mask, unchanged, at every future frame."""
    return np.repeat(storms.storm_mask(history[-1], 35.0)[None], n_steps, axis=0)


def test_label_day_sees_no_births_where_a_blob_is_only_advected():
    dbz = moving_blob(20, 30, 15, 0, 2)                     # one storm crossing the grid, never born
    rules = {"threshold_dbz": 35.0, "min_cells": 4, "persist_frames": 2, "quiet_frames": 2,
             "tolerance_km": 10.0, "k": 4}
    leads = (1, 2, 3, 4, 5, 6)
    region = np.ones((NY // 4, NX // 4), dtype=bool)
    advect = partial(advection.advected_storm_masks, threshold_dbz=35.0)

    t0s, _, y = labels.label_day(dbz, advect, leads, region, **rules)
    assert len(t0s) == 66                                   # t0 = 2..12, 6 leads each
    assert not np.isnan(y).any()                            # every block was scored ...
    assert not (y == 1).any()                               # ... and none is a birth

    # The same day without motion: the blocks the storm moves into are labelled births. So the
    # check above passes because of the advection, not because there was nothing to label.
    _, _, y_still = labels.label_day(dbz, persistence, leads, region, **rules)
    assert (y_still == 1).any()
