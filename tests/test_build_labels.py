"""Tests for scripts/build_labels.py on a synthetic storm day; tmp_path stands in for data/."""
import copy
import json
import subprocess
from datetime import datetime, timezone
from functools import partial

import numpy as np
import pytest
from conftest import blob

from scripts import build_labels
from stormlattice import advection, labels
from stormlattice.config import settings

NY, NX = 60, 80     # 15 x 20 blocks
DAY = "20220601"    # a real train day name; the frames below are synthetic
START_UNIX = int(datetime(2022, 6, 1, 10, tzinfo=timezone.utc).timestamp())
# The rules of settings.yaml, but for the small grid: an 8 km margin leaves blocks [1:14, 2:18].
RULES = {"threshold_dbz": 35.0, "min_cells": 4, "persist_frames": 2, "quiet_frames": 2,
         "leads": [1, 2, 3, 4, 5, 6], "tolerance_km": 10.0, "k": 4, "margin_km": 8.0,
         "region_shape": [15, 20], "cadence_min": 10}

# pysteps's outlier check has too few motion vectors on these frames; see tests/test_advection.py.
# With two blobs it also meets a singular covariance matrix and says so in a UserWarning.
pytestmark = [
    pytest.mark.filterwarnings("ignore:Singular matrix during outlier detection:UserWarning"),
    pytest.mark.filterwarnings("ignore:Degrees of freedom <= 0 for slice:RuntimeWarning"),
    pytest.mark.filterwarnings("ignore:divide by zero encountered in divide:RuntimeWarning"),
    pytest.mark.filterwarnings("ignore:invalid value encountered in multiply:RuntimeWarning"),
]


def write_day(path):
    """Write a 20-frame storm day file and return its dbz: one storm crossing the grid at
    2 columns per frame, and one that forms at frame 10 at cell (45, 30), which is block (11, 7).
    Frame times are 38 s after each 10-minute mark, like real MRMS frames.
    """
    dbz = np.stack([blob(NY, NX, 15, 15 + 2 * i) for i in range(20)])
    dbz[10:] = np.maximum(dbz[10:], blob(NY, NX, 45, 30))
    dbz = dbz.astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, dbz=dbz, times_unix=START_UNIX + 600 * np.arange(20) + 38)
    return dbz


@pytest.fixture
def data(tmp_path, monkeypatch):
    """tmp_path as the data directory, with the synthetic day in frames/ and the small-grid rules."""
    monkeypatch.setenv("STORM_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(build_labels, "label_settings", lambda settings: dict(RULES))
    write_day(tmp_path / "frames" / f"{DAY}.npz")
    return tmp_path


def test_label_settings_from_settings_yaml():
    rules = build_labels.label_settings(settings())
    assert rules["leads"] == [1, 2, 3, 4, 5, 6] and rules["quiet_frames"] == 2 and rules["k"] == 4
    assert rules["region_shape"] == [90, 114] and rules["cadence_min"] == 10
    assert json.loads(json.dumps(rules)) == rules           # JSON-safe: the manifest stores it as is


def test_label_settings_refuses_minutes_that_are_not_whole_frames():
    bad_lead = copy.deepcopy(settings())                    # settings() is cached: never change it
    bad_lead["forecast"]["lead_times_min"] = [10, 25]
    with pytest.raises(ValueError, match="forecast.lead_times_min"):
        build_labels.label_settings(bad_lead)
    bad_quiet = copy.deepcopy(settings())
    bad_quiet["labels"]["quiet_before_min"] = 15
    with pytest.raises(ValueError, match="labels.quiet_before_min"):
        build_labels.label_settings(bad_quiet)


def test_label_settings_refuses_a_window_that_disagrees_with_persist_frames():
    bad_window = copy.deepcopy(settings())
    bad_window["labels"]["window_min"] = 20                 # but persist_frames = 2 spans 10 min
    with pytest.raises(ValueError, match="labels.window_min.*labels.persist_frames"):
        build_labels.label_settings(bad_window)


def test_git_commit_marks_a_work_tree_with_changes(monkeypatch):
    def fake_git(status):
        """Stands in for subprocess.run: HEAD is abc123, and `git status --porcelain` prints `status`."""
        def run(command, **kwargs):
            printed = "abc123\n" if "rev-parse" in command else status
            return subprocess.CompletedProcess(command, 0, stdout=printed)
        return run

    def no_git(command, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(build_labels.subprocess, "run", fake_git(""))
    assert build_labels.git_commit() == "abc123"
    monkeypatch.setattr(build_labels.subprocess, "run", fake_git(" M scripts/build_labels.py\n"))
    assert build_labels.git_commit() == "abc123-dirty"
    monkeypatch.setattr(build_labels.subprocess, "run", no_git)
    assert build_labels.git_commit() == "unknown"


def test_build_day_writes_the_label_file(tmp_path):
    dbz = write_day(tmp_path / "frames.npz")
    out = tmp_path / "labels" / "day.npz"
    stats = build_labels.build_day(tmp_path / "frames.npz", out, RULES)

    with np.load(out) as f:
        assert sorted(f.files) == ["labels", "lead_min", "t0_slot", "t0_unix"]
        t0_slot, t0_unix, lead_min, y = f["t0_slot"], f["t0_unix"], f["lead_min"], f["labels"]
    assert (t0_slot.dtype, t0_unix.dtype, lead_min.dtype, y.dtype) == (np.int16, np.int64, np.int16, np.int8)
    assert y.shape == (66, 15, 20)                          # t0 = 2..12, 6 leads each
    assert set(np.unique(y)) == {-1, 0, 1}
    assert list(out.parent.iterdir()) == [out]              # no .part left behind

    # the same day labelled directly: -1 exactly where label_day says NaN, and the same rows
    region = labels.evaluation_region(15, 20, 8.0, 4)
    advect = partial(advection.advected_storm_masks, threshold_dbz=35.0)
    t0s, leads, expected = labels.label_day(dbz, advect, (1, 2, 3, 4, 5, 6), region, threshold_dbz=35.0,
                                            min_cells=4, persist_frames=2, quiet_frames=2,
                                            tolerance_km=10.0, k=4)
    np.testing.assert_array_equal(y == -1, np.isnan(expected))
    np.testing.assert_array_equal(y == 1, expected == 1)
    np.testing.assert_array_equal(t0_slot, t0s)
    np.testing.assert_array_equal(lead_min, 10 * leads)
    np.testing.assert_array_equal(t0_unix, START_UNIX + 600 * t0s + 38)

    # the storm that forms at frame 10 is a birth, e.g. seen from t0 = 9 at +10 min
    row = np.flatnonzero((t0_slot == 9) & (lead_min == 10))[0]
    assert y[row, 11, 7] == 1
    assert stats["issue_times"] == 11
    assert stats["positives"] == (y == 1).sum() == sum(stats["positives_by_lead"])
    assert stats["negatives"] == (y == 0).sum() == sum(stats["negatives_by_lead"])
    assert stats["unknown_fraction"] == pytest.approx((y == -1).mean(), abs=1e-4)


def test_build_day_refuses_frames_of_another_shape(tmp_path):
    write_day(tmp_path / "frames.npz")
    with pytest.raises(ValueError, match="15 x 20 blocks"):
        build_labels.build_day(tmp_path / "frames.npz", tmp_path / "day.npz",
                               {**RULES, "region_shape": [90, 114]})
    assert not (tmp_path / "day.npz").exists()


def test_main_builds_a_day_and_its_manifest(data, capsys):
    build_labels.main(["--split", "train", "--days", DAY, "--workers", "1"])
    assert (data / "labels" / "train" / f"{DAY}.npz").exists()
    manifest = json.loads((data / "labels" / "train" / "manifest.json").read_text())
    assert manifest["rules"] == RULES
    assert manifest["generated_utc"].endswith("Z") and isinstance(manifest["git_commit"], str)
    assert list(manifest["days"]) == [DAY] and manifest["days"][DAY]["positives"] >= 1
    assert "+ 10 min" in capsys.readouterr().out            # the birth rate per lead was printed


def test_main_skips_a_day_already_built(data, capsys):
    run = ["--split", "train", "--days", DAY, "--workers", "1"]
    build_labels.main(run)                                  # file and manifest entry now exist
    out = data / "labels" / "train" / f"{DAY}.npz"
    out.write_bytes(b"stands in for the built file")        # to see whether a rerun touches it
    capsys.readouterr()
    build_labels.main(run)
    assert out.read_bytes() == b"stands in for the built file"
    assert f"{DAY} already on disk" in capsys.readouterr().out
    build_labels.main(run + ["--overwrite"])
    assert out.read_bytes() != b"stands in for the built file"


def test_label_file_the_manifest_does_not_list_is_rebuilt(data, monkeypatch, capsys):
    days = [DAY, "20220603", "20220605"]                    # the first three train days
    for day in days[1:]:
        write_day(data / "frames" / f"{day}.npz")
    run = ["--split", "train", "--workers", "1"]
    manifest_path = data / "labels" / "train" / "manifest.json"
    build_labels.main(run)
    assert list(json.loads(manifest_path.read_text())["days"]) == days
    # the other 135 train days have no frames here: one line for all of them
    assert "No frames file: 135 days (first: 20220607, 20220609, 20220611)" in capsys.readouterr().out

    # the rules change, and the whole split is rebuilt while one frames file is away
    monkeypatch.setattr(build_labels, "label_settings", lambda settings: {**RULES, "tolerance_km": 5.0})
    frames = data / "frames" / "20220603.npz"
    frames.rename(frames.with_suffix(".away"))
    build_labels.main(run + ["--overwrite"])
    assert list(json.loads(manifest_path.read_text())["days"]) == [DAY, "20220605"]
    assert (data / "labels" / "train" / "20220603.npz").exists()    # left over from the old rules

    # the frames file is back: a plain rerun must not take the left-over file for a built day
    frames.with_suffix(".away").rename(frames)
    capsys.readouterr()
    build_labels.main(run)
    printed = capsys.readouterr().out
    assert "20220603 label file not in manifest, rebuilding" in printed
    assert f"{DAY} already on disk" in printed and "20220605 already on disk" in printed
    assert list(json.loads(manifest_path.read_text())["days"]) == days


def test_main_refuses_the_test_split_and_days_of_another_split(data):
    with pytest.raises(SystemExit, match="test days are opened only at the final evaluation"):
        build_labels.main(["--split", "test"])
    with pytest.raises(SystemExit, match="not in the train list"):
        build_labels.main(["--split", "train", "--days", "20250601"])       # a validation day
    assert not (data / "labels").exists()


def test_main_refuses_a_manifest_with_other_rules(data, monkeypatch):
    build_labels.main(["--split", "train", "--days", DAY, "--workers", "1"])
    other = {**RULES, "tolerance_km": 5.0}
    monkeypatch.setattr(build_labels, "label_settings", lambda settings: dict(other))
    with pytest.raises(SystemExit, match="different rules"):
        build_labels.main(["--split", "train", "--days", DAY, "--workers", "1"])
    with pytest.raises(SystemExit, match="without --days"):     # some days only: two sets of rules
        build_labels.main(["--split", "train", "--days", DAY, "--workers", "1", "--overwrite"])
    build_labels.main(["--split", "train", "--workers", "1", "--overwrite"])    # the whole split
    manifest = json.loads((data / "labels" / "train" / "manifest.json").read_text())
    assert manifest["rules"] == other and list(manifest["days"]) == [DAY]
