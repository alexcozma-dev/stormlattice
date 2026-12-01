"""Tests for the replay nowcast: the ensemble on tiny hand-made grids, the probabilities on a synthetic
day with a tiny model."""
import numpy as np
import pytest
import xgboost
from conftest import train_tiny_model, write_day

from stormlattice import archive, features, geography, grid, labels, nowcast, route
from stormlattice.birth_model import Calibrator, predict_birth

K = 4               # cells per block side
SHAPE = (12, 16)    # cells: 3 x 4 blocks
# A route along row 5, columns 2 .. 5: it crosses blocks (1, 0) and (1, 1).
ROUTE_CELLS = np.array([[5, c] for c in range(2, 6)])


def advected_masks():
    """(3, 12, 16) advected storm masks: one storm cell in the top row, moving one column a frame."""
    advected = np.zeros((3, *SHAPE), dtype=bool)
    for i in range(3):
        advected[i, 0, 13 + i] = True
    return advected


def storm_now():
    """(12, 16) storm mask at t0: the cell the advected masks start from."""
    storm = np.zeros(SHAPE, dtype=bool)
    storm[0, 12] = True
    return storm


def test_ensemble_without_births_is_the_advected_storms():
    p = np.zeros((3, 3, 4))
    p[:, 2, 3] = np.nan                                     # no forecast there: counts as 0
    states = nowcast.ensemble_states(storm_now(), advected_masks(), p, n_members=5,
                                     rng=np.random.default_rng(0), k=K)
    assert states.shape == (4, 5, 12, 16) and states.dtype == bool
    assert (states[0] == storm_now()).all()                 # frame 0: what the radar saw, in every member
    assert (states[1:] == advected_masks()[:, None]).all()


def test_certain_birth_fills_its_block_from_its_lead_on():
    p = np.zeros((3, 3, 4))
    p[1, 0, 2] = 1.0                            # lead number 2, block (0, 2): rows 0-3, columns 8-11
    states = nowcast.ensemble_states(storm_now(), advected_masks(), p, n_members=5,
                                     rng=np.random.default_rng(0), k=K)
    block = np.zeros(SHAPE, dtype=bool)
    block[0:4, 8:12] = True
    assert (states[0] == storm_now()).all()
    assert (states[1] == advected_masks()[0]).all()         # not born yet
    assert (states[2] == (advected_masks()[1] | block)).all()       # all 16 cells, in every member
    assert (states[3] == (advected_masks()[2] | block)).all()       # and it stays, in place


def test_births_at_different_leads_are_independent_draws():
    # 0.5 at each of two leads: born by the first frame in half the members, by the second in 3 of 4
    p = np.full((2, 1, 1), 0.5)
    states = nowcast.ensemble_states(np.zeros((4, 4), dtype=bool), np.zeros((2, 4, 4), dtype=bool), p,
                                     n_members=4000, rng=np.random.default_rng(0), k=K)
    born = states[:, :, 0, 0].mean(axis=1)                  # the share of members, per frame
    assert born[0] == 0
    assert born[1] == pytest.approx(0.5, abs=4 * np.sqrt(0.25 / 4000))          # 4 standard errors
    assert born[2] == pytest.approx(0.75, abs=4 * np.sqrt(0.1875 / 4000))
    assert states.all(axis=(2, 3)).sum() == states.any(axis=(2, 3)).sum()       # a block is born whole


def test_members_are_fixed_by_the_day_and_the_slot():
    def members(day, slot):
        return nowcast.ensemble_states(storm_now(), advected_masks(), np.full((3, 3, 4), 0.3), 20,
                                       nowcast.rng_for(day, slot), K)

    assert (members("20220601", 7) == members("20220601", 7)).all()
    assert (members("20220601", 7) != members("20220601", 8)).any()
    assert (members("20220601", 7) != members("20220603", 7)).any()
    assert nowcast.rng_for("20220601", 7).random() == np.random.default_rng([20220601, 7]).random()


def test_ensemble_refuses_shapes_that_do_not_fit():
    with pytest.raises(ValueError, match="shapes do not fit"):
        nowcast.ensemble_states(storm_now(), advected_masks()[:2], np.zeros((3, 3, 4)), 5,
                                np.random.default_rng(0), K)


def test_route_risk_of_the_members():
    clear = np.zeros(SHAPE, dtype=bool)
    no_storms = np.zeros((3, *SHAPE), dtype=bool)

    def risk(p, frame, n_members=20):
        states = nowcast.ensemble_states(clear, no_storms, p, n_members, np.random.default_rng(0), K)
        return route.route_risk(states, ROUTE_CELLS, np.full(len(ROUTE_CELLS), frame), buffer_km=5), states

    p = np.zeros((3, 3, 4))
    assert risk(p, frame=3)[0] == 0.0                       # no storms and no births: every member is clear

    p[1, 1, 1] = 1.0                                        # a certain birth on the route at lead number 2
    assert risk(p, frame=1)[0] == 0.0                       # a flight before it forms
    assert risk(p, frame=2)[0] == 1.0 and risk(p, frame=3)[0] == 1.0

    far = np.zeros((3, 3, 4))
    far[0, 2, 3] = 1.0              # rows 8-11, columns 12-15: 3 rows (6.6 km) from the route, buffer 5 km
    assert risk(far, frame=3)[0] == 0.0

    half = np.zeros((3, 3, 4))
    half[0, 1, 0] = 0.5                                     # a coin flip on the route
    value, states = risk(half, frame=1, n_members=400)
    assert value == states[1, :, 5, 2].mean()               # the share of members in which it was born
    assert value == pytest.approx(0.5, abs=4 * np.sqrt(0.25 / 400))


def test_births_near_route_by_hand():
    p = np.zeros((2, 2, 3))                                 # leads +10 and +20, blocks 2 x 3
    p[:, 0, 0] = [0.02, 0.05]                               # best at +20
    p[:, 0, 1] = [0.30, 0.10]                               # best at +10, the likeliest
    p[:, 0, 2] = [0.90, 0.90]                               # likelier still, but 25 km away
    p[:, 1, 0] = np.nan                                     # no forecast
    p[:, 1, 1] = [0.05, 0.05]                               # ties with (0, 0) and is nearer; +10 comes first
    p[:, 1, 2] = [0.001, 0.0]
    km = np.array([[12.0, 0.0, 25.0],
                   [3.0, 4.04, 20.0]])
    assert nowcast.births_near_route(p, [10, 20], km, buffer_km=20) == [
        {"block_row": 0, "block_col": 1, "p": 0.3, "lead_min": 10, "km_to_route": 0.0},
        {"block_row": 1, "block_col": 1, "p": 0.05, "lead_min": 10, "km_to_route": 4.0},
        {"block_row": 0, "block_col": 0, "p": 0.05, "lead_min": 20, "km_to_route": 12.0},
    ]
    # with room for 5: the fourth is (1, 2), which is exactly 20 km away
    assert len(nowcast.births_near_route(p, [10, 20], km, buffer_km=20, n_max=5)) == 4
    assert nowcast.births_near_route(np.full((2, 2, 3), np.nan), [10, 20], km, buffer_km=20) == []


def test_birth_probabilities_on_a_synthetic_day(tmp_path, monkeypatch):
    artifacts = train_tiny_model(tmp_path, monkeypatch)
    booster = xgboost.Booster(model_file=artifacts / "model.json")
    calibrator = Calibrator.from_npz(artifacts / "calibration.npz")

    # conftest.write_day: 60 x 80 cells, 15 x 20 blocks; a storm forms at frame 10 in block (11, 7)
    write_day(tmp_path / "frames.npz")
    dbz, times = archive.load_day(tmp_path / "frames.npz")
    row_lats, lons = geography.cell_centres(29.0 - 60 * grid.CELL_DEG, 29.0, -82.0,
                                            -82.0 + 80 * grid.CELL_DEG)
    block_lons = features.block_centre_lons(lons, K)
    static = {name: np.zeros((15, 20), dtype=np.float32) for name in features.STATIC_NAMES}
    cfg = {"threshold_dbz": 35, "neighbourhood_km": 20, "area_radii_km": [20, 50], "echo_dbz": 20,
           "echo_radius_km": 20, "dist_cap_km": 300}        # the values of settings.yaml
    region = labels.evaluation_region(15, 20, 8.0, K)       # an 8 km margin: blocks [1:14, 2:18]
    leads_min = [10, 20, 30]

    p = nowcast.birth_probabilities(dbz, times, 12, static, row_lats, block_lons, cfg, booster, calibrator,
                                    leads_min, region)
    assert p.shape == (3, 15, 20) and p.dtype == np.float32
    assert np.isnan(p[:, ~region]).all() and not np.isnan(p[:, region]).any()
    assert (p[:, region] >= 0).all() and (p[:, region] <= 1).all()
    # by hand for one lead: the features of that lead, the model, then the calibrator
    stack = features.feature_stack(dbz, times, 12, [20], static, row_lats, block_lons, cfg)[0]
    by_hand = calibrator.predict(predict_birth(booster, stack.reshape(-1, stack.shape[-1]))).reshape(15, 20)
    np.testing.assert_allclose(p[1][region], by_hand[region], rtol=1e-6)
    # the tiny model knows one thing, max_dbz: the block with the storm is likelier than clear air
    assert p[0, 11, 7] > 10 * p[0, 5, 16] and p[0, 11, 7] > 0.5
