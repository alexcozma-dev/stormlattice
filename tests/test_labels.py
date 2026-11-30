import numpy as np
import pytest

from stormlattice import grid, labels, storms


def test_window_ending_before_last_frame():
    counts = np.zeros((10, 1, 1), dtype=int)
    counts[6:8] = 5                                         # storm in frames 6 and 7 of 10
    assert labels.storm_in_window(counts, 6, 4, 2).all()   # the case the flipped guard broke


def test_slices_that_would_wrap_raise():
    counts = np.zeros((4, 1, 1), dtype=int)
    with pytest.raises(ValueError):
        labels.quiet_before(counts, 1, 2)                   # would be counts[-1:1]: empty, "quiet"
    with pytest.raises(ValueError):
        labels.storm_in_window(counts, 3, 4, 2)             # runs past the last frame


def test_nothing_advected_explains_nothing():
    out = labels.near_advected(np.zeros((8, 12), dtype=bool), 10.0, 4)
    assert out.shape == (2, 3) and not out.any()


def test_margin_is_at_least_72_km_everywhere():
    region = labels.evaluation_region(90, 114, 72, grid.CELLS_PER_BLOCK)
    first_col = np.flatnonzero(region.any(axis=0))[0]
    assert first_col * grid.CELLS_PER_BLOCK * grid.dx_km(31.0) >= 72   # narrowest blocks


def test_birth_labels_synthetic_day():
    dbz = np.full((10, 8, 16), -32.0)
    dbz[6:8, 0:2, 0:2] = 45.0       # birth
    dbz[6:8, 0:2, 4:6] = 45.0       # explained by advection
    dbz[3:8, 4:6, 0:2] = 45.0       # not quiet
    dbz[6:8, 4:6, 12:14] = 45.0     # outside the region
    counts = grid.block_count(storms.storm_mask(dbz, 35.0), 4)
    advected = np.zeros((2, 8, 16), dtype=bool)
    advected[:, 0, 5] = True
    region = np.ones((2, 4), dtype=bool)
    region[1, 3] = False
    rules = {"min_cells": 4, "persist_frames": 2, "quiet_frames": 2, "tolerance_km": 0.0, "k": 4}

    out = labels.birth_labels(counts, labels.frames_known(dbz), 3, 3, advected, region, **rules)
    expected = np.array([[1.0, 0, 0, 0], [0, 0, 0, np.nan]])
    np.testing.assert_array_equal(out, expected)            # treats NaN == NaN as equal

    dbz[2] = np.nan                                         # a blank frame in the motion history
    out = labels.birth_labels(counts, labels.frames_known(dbz), 3, 3, advected, region, **rules)
    assert np.isnan(out).all()                              # unknown, never "no birth"

def persistence(history, n_steps):
    """Stand-in for advection: the t0 storm mask, unchanged, at every future frame."""
    return np.repeat(storms.storm_mask(history[-1], 35.0)[None], n_steps, axis=0)


def test_label_day_finds_each_birth_once_per_lead():
    dbz = np.full((20, 8, 16), -32.0)
    dbz[10:14, 0:2, 0:2] = 45.0                 # one storm forms at frame 10
    dbz[15] = np.nan                            # one blank frame
    rules = {"threshold_dbz": 35.0, "min_cells": 4, "persist_frames": 2, "quiet_frames": 2,
             "tolerance_km": 0.0, "k": 4}
    t0s, leads, y = labels.label_day(dbz, persistence, (3, 4, 5, 6), np.ones((2, 4), bool), **rules)
    assert len(t0s) == 44                       # t0 = 2..12, 4 leads each (return outside the loop)
    births = y[:, 0, 0] == 1
    assert sorted(zip(t0s[births].tolist(), leads[births].tolist())) == [(4, 6), (5, 5), (6, 4), (7, 3)]
    assert np.isnan(y).all(axis=(1, 2)).sum() == 14
