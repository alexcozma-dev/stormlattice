"""Tests for scripts/build_replay.py on a short synthetic day with a tiny birth model; tmp_path stands in
for data/, artifacts/birth/ and web/replay/."""
import json
import shutil
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
from conftest import blob, train_tiny_model
from matplotlib import image as mpl_image

from scripts import build_replay
from stormlattice import features, geography, grid, overlay
from stormlattice.config import settings

DAY = "20220601"                # a real train day name; the frames are synthetic
SHAPE = (360, 456)              # the cells of the box in settings.yaml
N_SLOTS = 7
NO_FRAME = 3                    # this slot is all NaN, like a slot the archive found no frame for
LEADS = ["10", "20", "30", "40", "50", "60"]

# pysteps's outlier check has too few motion vectors on these frames; see tests/test_advection.py.
pytestmark = [
    pytest.mark.filterwarnings("ignore:Singular matrix during outlier detection:UserWarning"),
    pytest.mark.filterwarnings("ignore:Degrees of freedom <= 0 for slice:RuntimeWarning"),
    pytest.mark.filterwarnings("ignore:divide by zero encountered in divide:RuntimeWarning"),
    pytest.mark.filterwarnings("ignore:invalid value encountered in multiply:RuntimeWarning"),
]


def small_grid_inputs(cfg):
    """Stands in for build_replay.grid_inputs: the real box, with static features that are all 0."""
    box = cfg["grid"]
    row_lats, lons = geography.cell_centres(box["lat_min"], box["lat_max"], box["lon_min"], box["lon_max"])
    static = {name: np.zeros((90, 114), dtype=np.float32) for name in features.STATIC_NAMES}
    return static, row_lats, features.block_centre_lons(lons, grid.CELLS_PER_BLOCK)


@pytest.fixture
def replay(tmp_path, monkeypatch):
    """A 7-slot day from 17:40 UTC with one storm near the route, and where build_replay reads and writes.

    The storm (conftest.blob, 50 dBZ at its centre) starts 10 cells west of SunTrax, which is in
    cell (144, 284), and moves 2 cells east per frame. Slot 3 has no frame.
    Returns (artifacts folder for a model, replay folder of the day).
    """
    monkeypatch.setenv("STORM_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(build_replay, "REPLAY_DIR", tmp_path / "replay")
    monkeypatch.setattr(build_replay, "ARTIFACTS_DIR", tmp_path / "artifacts" / "birth")
    monkeypatch.setattr(build_replay, "grid_inputs", small_grid_inputs)
    dbz = np.stack([blob(*SHAPE, 144, 274 + 2 * i) for i in range(N_SLOTS)]).astype(np.float32)
    dbz[NO_FRAME] = np.nan
    start = datetime(2022, 6, 1, 17, 40, 38, tzinfo=timezone.utc)
    frames = tmp_path / "data" / "frames"
    frames.mkdir(parents=True)
    times = [start + timedelta(minutes=10 * i) for i in range(N_SLOTS)]
    np.savez_compressed(frames / f"{DAY}.npz", dbz=dbz, times_unix=[int(t.timestamp()) for t in times])
    return tmp_path / "artifacts" / "birth", tmp_path / "replay" / DAY


def read(path):
    return json.loads(path.read_text())


def test_without_a_model_every_card_is_the_persistence_baseline(replay, tmp_path, capsys):
    _, out = replay
    build_replay.main([DAY])
    assert "no longer lists briefings" not in capsys.readouterr().out
    assert not (tmp_path / "data" / "test_opened.json").exists()        # a train day opens nothing
    index = read(out / "index.json")
    assert "birth_legend" not in index and "model" not in index
    assert [set(frame) for frame in index["frames"]] == [{"time_utc", "obs", "route"}] * N_SLOTS
    assert [read(out / frame["route"])["method"] for frame in index["frames"]] == ["persistence"] * N_SLOTS
    assert index["frames"][NO_FRAME]["obs"] is None
    assert list(out.glob("birth_*")) == []
    assert read(out / "route_1740.json")["storms_near_route"] is True       # the storm is 20 km from SunTrax

    # A rebuild writes index.json without the briefings an earlier build_briefings run listed, and says so.
    (out / "index.json").write_text(json.dumps({**index, "briefings": [{"file": "briefing_1800.json"}]}))
    build_replay.main([DAY])
    assert "briefings" not in read(out / "index.json")
    assert (f"index.json no longer lists briefings: run scripts/build_briefings.py {DAY}\n"
            in capsys.readouterr().out)
    build_replay.main([DAY])                                # nothing was listed this time: no reminder
    assert "no longer lists briefings" not in capsys.readouterr().out


def test_with_a_model_the_slots_with_history_get_the_forecast(replay, tmp_path, monkeypatch):
    artifacts, out = replay
    train_tiny_model(tmp_path, monkeypatch)
    monkeypatch.setenv("STORM_DATA_DIR", str(tmp_path / "data"))     # train_tiny_model moved it
    seeds = []
    rng_for = build_replay.nowcast.rng_for
    monkeypatch.setattr(build_replay.nowcast, "rng_for", lambda day, slot: seeds.append((day, slot)) or
                        rng_for(day, slot))
    build_replay.main([DAY])
    index = read(out / "index.json")
    cards = [read(out / frame["route"]) for frame in index["frames"]]

    # Slots 0 and 1 have too little history; slot 3 has no frame; slots 4 and 5 have slot 3 in
    # their history. That leaves 2 and 6.
    forecast = [2, 6]
    assert seeds == [(DAY, 2), (DAY, 6)]            # the members of a slot are seeded by the day and the slot
    assert [card["method"] for card in cards] == ["advection+births" if slot in forecast else "persistence"
                                                  for slot in range(N_SLOTS)]
    assert cards[NO_FRAME]["level"] == "unavailable"
    assert cards[0] == {**cards[0], "level": "observed", "storms_near_route": True}     # unchanged baseline

    cfg = settings()
    for slot in forecast:
        card = cards[slot]
        assert card["members"] == cfg["forecast"]["ensemble_members"] == 200
        assert 0 <= card["risk"] <= 1 and card["level"] in ("green", "amber", "red")
        assert card["thresholds"] == {"green_below": cfg["risk"]["green_below"],
                                      "red_above": cfg["risk"]["red_above"]}
        assert [d["offset_min"] for d in card["departures"]] == cfg["route"]["departures_min"]
        assert all(0 <= d["risk"] <= 1 for d in card["departures"])
        assert card["departures"][0]["risk"] == card["risk"]
        assert "never decay" in card["label"] and "200 members" in card["label"]
        assert card["label"].count(".") == 2 and card["label"].endswith(".")    # "0.08 deg" and the full stop
        assert card["buffer_km"] == cfg["risk"]["buffer_km"] and card["storm_cells_near_route"] > 0
        births = card["births_near_route"]
        assert 1 <= len(births) <= 3
        assert all(set(b) == {"block_row", "block_col", "p", "lead_min", "km_to_route"} for b in births)
        assert [b["p"] for b in births] == sorted((b["p"] for b in births), reverse=True)
        assert all(b["km_to_route"] <= cfg["risk"]["buffer_km"] and b["lead_min"] in (10, 20, 30, 40, 50, 60)
                   for b in births)
    # The storm sits on the route and the advected storm never decays: every member meets it.
    assert cards[6]["risk"] == 1.0 and cards[6]["level"] == "red"
    assert cards[6]["reason"] == "100% of ensemble members meet a storm."

    # birth PNGs: one per lead for the forecast slots, none for the others
    assert [slot for slot, frame in enumerate(index["frames"]) if frame["births"] is not None] == forecast
    assert index["frames"][2]["births"] == {lead: f"birth_1800_{lead}.png" for lead in LEADS}
    assert sorted(p.name for p in out.glob("birth_*")) == sorted(
        f"birth_{hhmm}_{lead}.png" for hhmm in ("1800", "1840") for lead in LEADS)
    image = mpl_image.imread(out / "birth_1840_30.png")
    rows = overlay.mercator_rows(cfg["grid"]["lat_min"], cfg["grid"]["lat_max"], SHAPE[0])
    assert image.shape == (len(rows), SHAPE[1], 4)                  # the same size as the radar image
    assert image.shape == mpl_image.imread(out / "obs_1840.png").shape
    assert image[0, 0, 3] == 0                                      # outside the evaluation region
    shown = image[..., 3] > 0
    assert shown.any() and not shown.all()
    colours = {tuple(round(255 * float(v)) for v in rgb) for rgb in image[shown][:, :3]}
    assert colours <= {tuple(int(v) for v in rgb) for rgb in overlay.BIRTH_RGB}

    assert index["birth_legend"] == [{"percent": percent, "rgb": build_replay.hex_colour(rgb)}
                                     for percent, rgb in zip([0.1, 0.3, 1.0, 3.0, 10.0], overlay.BIRTH_RGB)]
    report = read(artifacts / "report.json")
    assert index["model"] == {"trained_commit": report["git_commit"],
                              "validation_bss_raw": report["scores"]["overall"]["bss_raw_vs_climatology"]}
    assert "briefings" not in index

    # A rebuild draws the same members (seeded by day and slot); with test scores the model block has them.
    (artifacts / "test_report.json").write_text(json.dumps({
        "days": {"scored": 31},
        "scores": {"core": {"capture_top1_calibrated": 0.202, "capture_top1_climatology": 0.024,
                            "capture_top1_calibrated_interval95": [0.18, 0.225], "auc_calibrated": 0.884,
                            "bss_calibrated_vs_climatology": 0.002,
                            "bss_calibrated_vs_climatology_interval95": [0.001, 0.003]}}}))
    build_replay.main([DAY])
    assert [read(out / frame["route"]) for frame in index["frames"]] == cards
    assert read(out / "index.json")["model"] == {
        **index["model"], "test_capture1_core": 0.202, "test_capture1_clim": 0.024,
        "capture1_interval95": [0.18, 0.225], "test_auc_core": 0.884, "test_bss_core": 0.002,
        "interval95": [0.001, 0.003], "test_days": 31}


def test_a_held_out_day_needs_the_flag_and_is_then_recorded(replay, tmp_path, capsys):
    data = tmp_path / "data"
    shutil.copy(data / "frames" / f"{DAY}.npz", data / "frames" / "20260601.npz")     # a test day's name
    with pytest.raises(SystemExit, match="20260601 is a test day"):
        build_replay.main(["20260601"])
    assert not replay[1].parent.exists() and not (data / "test_opened.json").exists()   # refused: no record

    build_replay.main(["20260601", "--allow-test-day"])
    assert (tmp_path / "replay" / "20260601" / "index.json").exists()
    opened = read(data / "test_opened.json")
    assert len(opened) == 1 and set(opened[0]) == {"utc", "git_commit", "script", "argv", "reason"}
    assert opened[0]["script"] == "scripts/build_replay.py"
    assert opened[0]["argv"] == ["20260601", "--allow-test-day"]
    assert opened[0]["reason"] == "replay build for a held-out day"

    # the reminder after a rebuild names the flag for such a day
    index_path = tmp_path / "replay" / "20260601" / "index.json"
    index_path.write_text(json.dumps({**read(index_path), "briefings": [{"file": "briefing_1800.json"}]}))
    capsys.readouterr()
    build_replay.main(["20260601", "--allow-test-day"])
    assert "run scripts/build_briefings.py 20260601 --allow-test-day\n" in capsys.readouterr().out
    assert len(read(data / "test_opened.json")) == 2                    # every such run is on record
