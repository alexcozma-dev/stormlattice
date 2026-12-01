"""Tests for scripts/select_replay_days.py on synthetic days; tmp_path stands in for data/ and days.yaml."""
import json
import re
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
import yaml

from scripts import select_replay_days

SHAPE = (360, 456)              # the cells of the box in settings.yaml
# SunTrax, the start of the route, is in cell (144, 284): (31.00 - 28.114) / 0.02 = 144.3 rows from
# the north edge, (87.52 - 81.829) / 0.02 = 284.6 columns from the west edge.
ROUTE_ROW, ROUTE_COL = 144, 284
FRAME_HHMM = ("15:50", "16:00", "20:00", "23:50")      # the first one is before the 16:00-24:00 window
TEST_DAYS = ["20260601", "20260604", "20260607", "20260610", "20260613"]
DAYS_YAML = """\
# Storm days, fixed by rule. This comment must survive --write.
train:
  - "20220601"

validation:
  - "20250601"

test:
{test}
replay: []
"""


def at(hhmm, day="20260601"):
    """A UTC time on the given day."""
    return datetime.strptime(f"{day} {hhmm}", "%Y%m%d %H:%M").replace(tzinfo=timezone.utc)


def write_frames(path, day, storm_cells, no_coverage=()):
    """A frames file with the four frames of FRAME_HHMM: clear air, with storms next to the route.

    storm_cells: per frame, how many cells of row ROUTE_ROW, from ROUTE_COL eastwards, are at 40 dBZ
    (at most 20 cells, 40 km: all within 50 km of the route). Frames listed in no_coverage are all NaN.
    Every frame also has a storm far from the route, at (10, 10), which must never be counted.
    """
    dbz = np.full((len(FRAME_HHMM), *SHAPE), -32.0, dtype=np.float32)
    dbz[:, 10, 10] = 60.0
    for i, n in enumerate(storm_cells):
        dbz[i, ROUTE_ROW, ROUTE_COL:ROUTE_COL + n] = 40.0
    dbz[list(no_coverage)] = np.nan
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, dbz=dbz, times_unix=[int(at(hhmm, day).timestamp()) for hhmm in FRAME_HHMM])


@pytest.fixture
def data(tmp_path, monkeypatch):
    """tmp_path as the data directory and the home of days.yaml, with frames for the five test days.

    Storm cells in the window: 20260607 has 12, 20260601 has 6, 20260610 has 2, the other two none.
    20260604 has none because two of its three window frames have no radar coverage.
    """
    monkeypatch.setenv("STORM_DATA_DIR", str(tmp_path))
    days_file = tmp_path / "days.yaml"
    days_file.write_text(DAYS_YAML.format(test="".join(f'  - "{day}"\n' for day in TEST_DAYS)))
    monkeypatch.setattr(select_replay_days, "DAYS_FILE", days_file)
    frames = tmp_path / "frames"
    write_frames(frames / "20260601.npz", "20260601", [20, 3, 3, 0])        # the 20 are before 16:00
    write_frames(frames / "20260604.npz", "20260604", [0, 0, 0, 0], no_coverage=(2, 3))
    write_frames(frames / "20260607.npz", "20260607", [0, 0, 12, 0])
    write_frames(frames / "20260610.npz", "20260610", [0, 0, 0, 2])
    write_frames(frames / "20260613.npz", "20260613", [5, 0, 0, 0])         # the 5 are before 16:00
    return tmp_path


def test_corridor_activity_counts_storm_cells_near_the_route_in_the_window():
    near = np.zeros((3, 4), dtype=bool)
    near[1, 1:3] = True                                     # two cells count
    times = [at("15:50"), at("16:00"), at("19:00"), at("23:50"), at("00:00") + timedelta(days=1)]
    dbz = np.full((5, 3, 4), -32.0)
    dbz[0, 1, 1:3] = 50                                     # 15:50: before the window
    dbz[1, 1, 1], dbz[1, 1, 2], dbz[1, 0, 0] = 35, 34.9, 60     # 16:00: one storm cell; (0, 0) is not near
    dbz[2, 1, 1], dbz[2, 1, 2] = np.nan, 40                 # 19:00: one storm cell, and no full coverage
    dbz[4, 1, 1:3] = 50                                     # 00:00 the next day: after the window
    # frames in the window: 16:00, 19:00 and 23:50; the one at 19:00 has a NaN near the route
    assert select_replay_days.corridor_activity(dbz, times, near, threshold_dbz=35) == (2, 3, 2)


def test_choose_by_hand():
    activity = {                        # day: (storm cells, frames, frames with coverage)
        "20260601": (50, 48, 48),
        "20260604": (0, 48, 43),        # 43 / 48 = 89.6% coverage: quiet only because radar is missing
        "20260607": (10, 48, 48),
        "20260610": (30, 48, 48),
        "20260613": (20, 48, 48),
        "20260616": (10, 10, 9),        # exactly 90% coverage, and as quiet as 20260607
    }
    assert select_replay_days.rank(activity) == ["20260601", "20260610", "20260613", "20260607", "20260616",
                                                 "20260604"]
    # sums above 0: 50, 30, 20, 10, 10. The median is 20. Two covered days have 10: the earlier is quietest.
    assert select_replay_days.choose(activity, 0.9) == {"busiest": "20260601", "median": "20260613",
                                                        "quietest": "20260607"}
    # without 20260616 the sums above 0 are 50, 30, 20, 10: the lower of 20 and 30
    del activity["20260616"]
    assert select_replay_days.choose(activity, 0.9)["median"] == "20260613"
    # with coverage of 85% enough, the day with missing radar is the quietest
    assert select_replay_days.choose(activity, 0.85)["quietest"] == "20260604"
    only_day = select_replay_days.choose({"20260604": (0, 48, 43)}, 0.9)     # no storms, too little coverage
    assert only_day == {"busiest": "20260604", "median": None, "quietest": None}
    assert select_replay_days.choose({}, 0.9) == {"busiest": None, "median": None, "quietest": None}


def test_main_prints_the_ranking_and_writes_nothing_without_write(data, capsys):
    before = (data / "days.yaml").read_text()
    select_replay_days.main([])
    printed = capsys.readouterr().out
    rows = [line.split() for line in printed.splitlines() if re.match(r"\s+\d+ 2026", line)]
    # rank, day, storm cells, frames, coverage, and the role of the three chosen days
    assert rows == [["1", "20260607", "12", "3", "100%", "busiest"],
                    ["2", "20260601", "6", "3", "100%", "median"],
                    ["3", "20260610", "2", "3", "100%"],
                    ["4", "20260604", "0", "3", "33%"],             # not the quietest: too little coverage
                    ["5", "20260613", "0", "3", "100%", "quietest"]]
    assert (data / "days.yaml").read_text() == before
    assert not (data / "test_opened.json").exists()         # looking at the ranking is not recorded


def test_write_puts_the_three_days_and_the_rule_into_days_yaml_once(data):
    days_file = data / "days.yaml"
    before = days_file.read_text()
    select_replay_days.main(["--write"])
    after = days_file.read_text()
    days = yaml.safe_load(after)
    assert days["replay"] == ["20260607", "20260601", "20260613"]       # busiest, median, quietest
    assert {**days, "replay": []} == yaml.safe_load(before)             # the other lists are untouched
    head = before.removesuffix("replay: []\n")
    assert after.startswith(head)                                       # and so is every line above
    comment = after[len(head):after.index("replay:\n")]
    assert all(line.startswith("#") for line in comment.splitlines())
    assert "chosen before any test score" in comment and "Rule:" in comment
    assert re.search(r"on \d{4}-\d{2}-\d{2} \(UTC\)", comment)
    assert "20260607, 12 storm cells" in comment and "within 50 km" in comment and "35 dBZ" in comment
    assert list(data.glob("*.part")) == []
    opened = json.loads((data / "test_opened.json").read_text())       # the run that wrote is on record
    assert len(opened) == 1 and set(opened[0]) == {"utc", "git_commit", "script", "argv", "reason"}
    assert opened[0]["script"] == "scripts/select_replay_days.py" and opened[0]["argv"] == ["--write"]
    assert opened[0]["reason"] == "replay-day selection from observed radar; no labels or scores"

    with pytest.raises(SystemExit, match="replay in .* is not empty"):
        select_replay_days.main(["--write"])
    assert days_file.read_text() == after
    assert len(json.loads((data / "test_opened.json").read_text())) == 1   # a refused --write: no record


def test_write_is_refused_when_a_test_day_has_no_frames(data, capsys):
    (data / "frames" / "20260610.npz").unlink()
    before = (data / "days.yaml").read_text()
    with pytest.raises(SystemExit, match="some have no frames file"):
        select_replay_days.main(["--write"])
    assert "No frames file: 1 test days (20260610)" in capsys.readouterr().out
    assert (data / "days.yaml").read_text() == before
    assert not (data / "test_opened.json").exists()


def test_write_is_refused_when_the_rule_gives_a_day_twice(data):
    # two test days, both with storms: the lower median and the quietest are the same day
    (data / "days.yaml").write_text(DAYS_YAML.format(test='  - "20260601"\n  - "20260607"\n'))
    with pytest.raises(SystemExit, match="does not give three different days"):
        select_replay_days.main(["--write"])
    assert yaml.safe_load((data / "days.yaml").read_text())["replay"] == []
