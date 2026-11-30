"""Tests for the birth-model features on a small synthetic grid, with a static dict built by hand."""
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
from conftest import blob

from stormlattice import features, geography, grid
from stormlattice.features import FEATURE_NAMES

NY, NX, K = 60, 80, 4                                   # 15 x 20 blocks
LAT_MAX, LON_MIN = 29.0, -82.0                          # block column 12 is centred on 81.0 W
ROW_LATS, LONS = geography.cell_centres(LAT_MAX - NY * grid.CELL_DEG, LAT_MAX,
                                        LON_MIN, LON_MIN + NX * grid.CELL_DEG)
BLOCK_LONS = features.block_centre_lons(LONS, K)
CFG = {"threshold_dbz": 35, "neighbourhood_km": 20, "area_radii_km": [20, 50], "echo_dbz": 20,
       "echo_radius_km": 20, "dist_cap_km": 300}
# Static features that are easy to recognise: 0.5, 1.5, ... in the order of FEATURE_NAMES.
STATIC = {name: np.full((NY // K, NX // K), i + 0.5, dtype=np.float32)
          for i, name in enumerate(features.STATIC_NAMES)}
LEADS_MIN = (10, 20, 30, 40, 50, 60)
T0 = 3


def frame_times(t0_time=datetime(2022, 6, 1, 17, 14, tzinfo=timezone.utc), n=6):
    """n frame times 10 minutes apart, with frame T0 at t0_time."""
    return [t0_time + timedelta(minutes=10 * (i - T0)) for i in range(n)]


def clear_air(n=6):
    return np.full((n, NY, NX), -32.0, dtype=np.float32)


def stack(dbz, times=None, leads_min=LEADS_MIN):
    """feature_stack for issue frame T0 of `dbz`, with the grid, static features and settings above."""
    return features.feature_stack(dbz, times or frame_times(), T0, leads_min, STATIC, ROW_LATS,
                                  BLOCK_LONS, CFG)


def column(out, name):
    """One feature of a feature_stack result: (leads, by, bx)."""
    return out[..., FEATURE_NAMES.index(name)]


def test_shape_dtype_and_feature_order():
    assert FEATURE_NAMES == [
        "dist_atlantic_km", "dist_gulf_km", "water_frac_5km", "water_frac_20km", "land_frac",
        "max_dbz", "nbhd_max_dbz", "nbhd_max_trend", "dist_storm_km",
        "storm_area_20km_km2", "storm_area_50km_km2", "echo_area_20km_km2",
        "solar_hour_sin", "solar_hour_cos", "day_of_year", "lead_min"]
    out = stack(clear_air())
    assert out.shape == (6, 15, 20, 16) and out.dtype == np.float32
    for j in range(5):                                  # the static features, by their made-up values
        assert np.all(out[..., j] == j + 0.5)
    assert np.all(column(out, "max_dbz") == -32.0)
    assert np.all(column(out, "day_of_year") == 152)    # June 1
    for i, lead_min in enumerate(LEADS_MIN):
        assert np.all(column(out, "lead_min")[i] == lead_min)


def test_needs_a_frame_before_t0():
    with pytest.raises(ValueError, match="t0 = 0"):
        features.feature_stack(clear_air(), frame_times(), 0, LEADS_MIN, STATIC, ROW_LATS, BLOCK_LONS, CFG)


def test_arguments_must_be_on_one_grid_of_blocks():
    two_cell_blocks = features.block_centre_lons(LONS, 2)       # 40 block columns: not this grid's 20
    with pytest.raises(ValueError, match="dbz frames 60 x 80, row_lats 60, block_lons 40"):
        features.feature_stack(clear_air(), frame_times(), T0, LEADS_MIN, STATIC, ROW_LATS,
                               two_cell_blocks, CFG)
    with pytest.raises(ValueError, match="shapes do not fit"):  # a row of latitudes too many
        features.feature_stack(clear_air(), frame_times(), T0, LEADS_MIN, STATIC, np.append(ROW_LATS, 27.0),
                               BLOCK_LONS, CFG)


def test_radii_in_settings_must_match_the_feature_names():
    with pytest.raises(ValueError, match="storm_area_30km_km2"):
        features.feature_stack(clear_air(), frame_times(), T0, LEADS_MIN, STATIC, ROW_LATS, BLOCK_LONS,
                               {**CFG, "area_radii_km": [30, 50]})


def test_no_leakage_from_frames_after_t0():
    dbz = np.stack([blob(NY, NX, 30, 20 + 2 * i) for i in range(6)]).astype(np.float32)
    times = frame_times()
    before = stack(dbz, times)
    dbz[T0 + 1:] = np.random.default_rng(0).uniform(-32, 60, size=dbz[T0 + 1:].shape)
    times[T0 + 1:] = [t + timedelta(days=40) for t in times[T0 + 1:]]
    np.testing.assert_array_equal(stack(dbz, times), before)


def test_no_coverage_gives_nan_radar_features_and_only_there():
    dbz = np.stack([blob(NY, NX, 40, 40)] * 6).astype(np.float32)
    dbz[T0, :20] = np.nan                               # rows 0-19 = block rows 0-4: no coverage at t0
    out = stack(dbz)
    radar = out[..., 5:12]
    assert FEATURE_NAMES[5:12] == ["max_dbz", "nbhd_max_dbz", "nbhd_max_trend", "dist_storm_km",
                                   "storm_area_20km_km2", "storm_area_50km_km2", "echo_area_20km_km2"]
    assert np.isnan(radar[:, :5]).all()
    assert np.isfinite(radar[:, 5:]).all()
    assert np.isfinite(out[..., :5]).all() and np.isfinite(out[..., 12:]).all()     # static, clock, lead

    dbz[T0 - 1, 40:] = np.nan                           # block rows 10-14 not covered one frame earlier
    trend = column(stack(dbz), "nbhd_max_trend")
    assert np.isnan(trend[:, 10:]).all() and np.isfinite(trend[:, 5:10]).all()


def test_distance_to_one_storm_cell():
    dbz = clear_air()
    dbz[:, 30, 30] = 45.0                               # one storm cell, in block (7, 7)
    dist = column(stack(dbz), "dist_storm_km")[0]
    assert dist[7, 7] == 0
    assert abs(dist[7, 10] - 10 * grid.DX_KM) <= grid.DX_KM     # block columns 40-43: 10 cells east
    assert abs(dist[4, 7] - 11 * grid.DY_KM) <= grid.DY_KM      # block rows 16-19: 11 cells north
    assert np.all(column(stack(clear_air()), "dist_storm_km") == 300)   # no storm at all: the cap


def test_storm_and_echo_area_of_an_isolated_blob():
    frame = blob(NY, NX, 30, 30)                        # centred in block (7, 7), far from the edges
    dbz = np.stack([frame] * 6).astype(np.float32)
    out = stack(dbz)
    storm_km2 = ((frame >= 35) * grid.cell_area_km2(ROW_LATS)[:, None]).sum()    # 45 cells, about 195 km2
    echo_km2 = ((frame >= 20) * grid.cell_area_km2(ROW_LATS)[:, None]).sum()
    assert column(out, "storm_area_20km_km2")[0, 7, 7] == pytest.approx(storm_km2, rel=0.10)
    assert column(out, "storm_area_50km_km2")[0, 7, 7] == pytest.approx(storm_km2, rel=0.10)
    assert column(out, "echo_area_20km_km2")[0, 7, 7] == pytest.approx(echo_km2, rel=0.10)
    assert column(out, "storm_area_20km_km2")[0, 7, 19] == 0            # 100 km east: exactly nothing
    assert np.all(column(stack(clear_air()), "storm_area_50km_km2") == 0)


def test_trend_of_a_strengthening_blob():
    dbz = clear_air()
    dbz[T0 - 1, 28:32, 28:32] = 30.0                    # block (7, 7), one frame before t0 ...
    dbz[T0, 28:32, 28:32] = 45.0                        # ... and at t0
    out = stack(dbz)
    assert column(out, "nbhd_max_dbz")[0, 7, 7] == 45
    assert column(out, "nbhd_max_trend")[0, 7, 7] == 15
    assert column(out, "nbhd_max_trend")[0, 7, 9] == 15         # from 5 cells east of it: within 20 km
    assert column(out, "nbhd_max_trend")[0, 7, 19] == 0         # far away: clear air both times
    assert column(out, "max_dbz")[0, 7, 9] == -32               # the block itself is still clear


def test_solar_hour_at_the_target_time():
    assert BLOCK_LONS[12] == pytest.approx(-81.0)
    # frame T0 is at 17:14 UTC, so lead 10 targets 17:24 UTC: 17.4 h - 81 / 15 h = 12.0 h solar
    out = stack(clear_air(), leads_min=(10, 70))
    sin, cos = column(out, "solar_hour_sin"), column(out, "solar_hour_cos")
    assert sin[0, :, 12] == pytest.approx(0.0, abs=1e-6) and cos[0, :, 12] == pytest.approx(-1.0)
    # one hour later the target is 13.0 h solar: 15 degrees past noon
    assert sin[1, :, 12] == pytest.approx(-np.sin(np.radians(15)))
    assert cos[1, :, 12] == pytest.approx(-np.cos(np.radians(15)))
    assert features.solar_hour(datetime(2022, 6, 1, 2, 0, tzinfo=timezone.utc), -81.0) == pytest.approx(20.6)


def test_day_of_year_is_the_utc_date_of_the_target_time():
    # frame T0 is at 23:55 UTC on June 1 (day 152): +10 min is already June 2
    times = frame_times(datetime(2022, 6, 1, 23, 55, tzinfo=timezone.utc))
    day = column(stack(clear_air(), times, leads_min=(0, 10)), "day_of_year")
    assert np.all(day[0] == 152) and np.all(day[1] == 153)


def test_static_block_mean_of_a_known_pattern():
    geo = {name: np.zeros((8, 8), dtype=np.float32) for name in geography.FEATURE_NAMES[:4]}
    geo["dist_gulf_km"][:4, :4] = np.arange(16).reshape(4, 4)       # block (0, 0): mean of 0..15
    geo["water_frac_5km"][:4, 4:] = np.nan                          # block (0, 1): nothing known
    geo["water_frac_5km"][4:, :4] = 1.0
    geo["water_frac_5km"][4, 0] = np.nan                            # block (1, 0): one cell unknown
    geo["land_mask"] = np.zeros((8, 8), dtype=bool)
    geo["land_mask"][:2, :2] = True                                 # 4 of the 16 cells of block (0, 0)
    static = features.static_blocks(geo, 4)
    assert list(static) == features.STATIC_NAMES
    assert all(a.shape == (2, 2) and a.dtype == np.float32 for a in static.values())
    assert static["dist_gulf_km"][0, 0] == 7.5
    assert static["land_frac"].tolist() == [[0.25, 0.0], [0.0, 0.0]]
    assert np.isnan(static["water_frac_5km"][0, 1]) and static["water_frac_5km"][1, 0] == 1.0
