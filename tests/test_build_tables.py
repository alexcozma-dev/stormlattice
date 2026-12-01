"""Tests for scripts/build_tables.py on a synthetic storm day, labelled by build_labels.build_day."""
import json

import numpy as np
import pytest
from conftest import RULES, write_day

from scripts import build_labels, build_tables
from stormlattice import archive, features, geography, grid

DAY = "20220601"                                        # a real train day name; the frames are synthetic
NY, NX, K = 60, 80, 4                                   # 15 x 20 blocks, as conftest.write_day makes them
ROW_LATS, LONS = geography.cell_centres(29.0 - NY * grid.CELL_DEG, 29.0, -82.0, -82.0 + NX * grid.CELL_DEG)
BLOCK_LONS = features.block_centre_lons(LONS, K)
CFG = {"threshold_dbz": 35, "neighbourhood_km": 20, "area_radii_km": [20, 50], "echo_dbz": 20,
       "echo_radius_km": 20, "dist_cap_km": 300}        # the values of settings.yaml
# Static features by hand: feature number i is i + (block number / 1000), so every block differs.
STATIC = {name: (i + np.arange(300).reshape(15, 20) / 1000).astype(np.float32)
          for i, name in enumerate(features.STATIC_NAMES)}
GRID = (STATIC, ROW_LATS, BLOCK_LONS)

# pysteps's outlier check has too few motion vectors on these frames; see tests/test_advection.py.
pytestmark = [
    pytest.mark.filterwarnings("ignore:Singular matrix during outlier detection:UserWarning"),
    pytest.mark.filterwarnings("ignore:Degrees of freedom <= 0 for slice:RuntimeWarning"),
    pytest.mark.filterwarnings("ignore:divide by zero encountered in divide:RuntimeWarning"),
    pytest.mark.filterwarnings("ignore:invalid value encountered in multiply:RuntimeWarning"),
]


@pytest.fixture
def day(tmp_path):
    """The synthetic day's frames file and label file: (frames_path, labels_path)."""
    frames_path, labels_path = tmp_path / "frames.npz", tmp_path / "labels.npz"
    write_day(frames_path)
    build_labels.build_day(frames_path, labels_path, RULES)
    return frames_path, labels_path


def build(day, out_path, negative_fraction, seed=1):
    """build_table_day on the synthetic day: (stats, the arrays of the table file)."""
    stats = build_tables.build_table_day(*day, out_path, *GRID, CFG, negative_fraction, seed)
    with np.load(out_path) as f:
        return stats, {name: f[name] for name in f.files}


def labels_of_rows(labels_path, table):
    """The label-file value for every row of a table, found by its issue time, lead and block."""
    with np.load(labels_path) as f:
        row_of = {pair: i for i, pair in enumerate(zip(f["t0_slot"].tolist(), f["lead_min"].tolist()))}
        labels = f["labels"]
    rows = [row_of[pair] for pair in zip(table["t0_slot"].tolist(), table["lead_min"].tolist())]
    return labels[rows, table["block_row"], table["block_col"]], labels


def test_complete_table_has_one_row_per_known_label(day, tmp_path):
    stats, table = build(day, tmp_path / "table.npz", 1.0)             # what validation days get
    from_file, labels = labels_of_rows(day[1], table)
    n = int((labels >= 0).sum())                                        # -1 (unknown) never becomes a row
    assert stats["rows"] == n and table["X"].shape == (n, 16)
    assert {name: a.dtype for name, a in table.items() if name != "feature_names"} == {
        "X": np.float32, "y": np.int8, "w": np.float32, "t0_slot": np.int16, "lead_min": np.int16,
        "block_row": np.int16, "block_col": np.int16}
    assert table["feature_names"].tolist() == features.FEATURE_NAMES
    np.testing.assert_array_equal(table["y"], from_file)                # each row has its block's label
    assert set(np.unique(table["y"])) == {0, 1}
    assert np.all(table["w"] == 1)
    assert stats["positives"] == (labels == 1).sum() >= 1
    assert stats["negatives_kept"] == stats["negatives_seen"] == (labels == 0).sum()
    assert list(tmp_path.glob("*.part")) == []


def test_thinning_keeps_every_birth_and_weights_the_kept_no_births(day, tmp_path):
    stats, table = build(day, tmp_path / "table.npz", 0.1)
    from_file, labels = labels_of_rows(day[1], table)
    np.testing.assert_array_equal(table["y"], from_file)
    assert stats["positives"] == (table["y"] == 1).sum() == (labels == 1).sum()     # every birth
    assert np.all(table["w"][table["y"] == 1] == 1)
    assert np.allclose(table["w"][table["y"] == 0], 10)                 # 1 / 0.1
    # each of the `seen` no-birth rows is kept with probability 0.1: a binomial count
    seen = int((labels == 0).sum())
    assert stats["negatives_seen"] == seen > 10000
    assert abs(stats["negatives_kept"] - 0.1 * seen) <= 4 * np.sqrt(seen * 0.1 * 0.9)
    assert stats["rows"] == stats["positives"] + stats["negatives_kept"] == len(table["y"])


def test_a_row_holds_the_features_of_its_issue_time_lead_and_block(day, tmp_path):
    _, table = build(day, tmp_path / "table.npz", 0.1)
    dbz, times = archive.load_day(day[0])
    first_birth = int(np.flatnonzero(table["y"] == 1)[0])
    for i in (0, len(table["y"]) // 2, len(table["y"]) - 1, first_birth):
        stack = features.feature_stack(dbz, times, int(table["t0_slot"][i]), [int(table["lead_min"][i])],
                                       *GRID, CFG)
        np.testing.assert_array_equal(table["X"][i], stack[0, table["block_row"][i], table["block_col"][i]])
    assert table["X"][first_birth, features.FEATURE_NAMES.index("lead_min")] == table["lead_min"][first_birth]


def test_same_seed_gives_the_same_table(day, tmp_path):
    _, first = build(day, tmp_path / "a.npz", 0.1, seed=7)
    _, again = build(day, tmp_path / "b.npz", 0.1, seed=7)
    _, other = build(day, tmp_path / "c.npz", 0.1, seed=8)
    for name in first:
        np.testing.assert_array_equal(first[name], again[name])
    different_rows = (len(other["y"]) != len(first["y"])
                      or not np.array_equal(other["block_col"], first["block_col"]))
    assert different_rows


def test_negative_fraction_must_be_a_share(day, tmp_path):
    with pytest.raises(ValueError, match="negative_fraction"):
        build(day, tmp_path / "table.npz", 0.0)
    assert not (tmp_path / "table.npz").exists()


@pytest.fixture
def data(tmp_path, monkeypatch):
    """tmp_path as the data directory: frames for two train days, labels (and their manifest) for DAY only."""
    monkeypatch.setenv("STORM_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(build_labels, "label_settings", lambda settings: dict(RULES))
    monkeypatch.setattr(build_tables, "grid_inputs", lambda settings: GRID)     # the small grid
    for name in (DAY, "20220603"):
        write_day(tmp_path / "frames" / f"{name}.npz")
    build_labels.main(["--split", "train", "--days", DAY, "--workers", "1"])
    return tmp_path


def test_main_builds_the_days_of_the_labels_manifest(data, capsys):
    labels_dir, tables_dir = data / "labels" / "train", data / "tables" / "train"
    # a label file that the labels manifest does not list must not be used
    (labels_dir / "20220603.npz").write_bytes((labels_dir / f"{DAY}.npz").read_bytes())
    capsys.readouterr()
    build_tables.main(["--split", "train", "--workers", "1"])
    printed = capsys.readouterr().out
    assert "No labels: 137 days (first: 20220603, 20220605, 20220607)" in printed
    assert "weighted birth rate" in printed
    assert sorted(p.name for p in tables_dir.iterdir()) == [f"{DAY}.npz", "manifest.json"]

    manifest = json.loads((tables_dir / "manifest.json").read_text())
    labels_manifest = json.loads((labels_dir / "manifest.json").read_text())
    assert list(manifest["days"]) == [DAY] and manifest["generated_utc"].endswith("Z")
    assert manifest["rules"] == {"feature_names": features.FEATURE_NAMES, "features": CFG,
                                 "negative_fraction": 0.02, "labels_rules": RULES}
    stats = manifest["days"][DAY]
    assert stats["rows"] == stats["positives"] + stats["negatives_kept"] < stats["negatives_seen"]
    assert stats["labels_git_commit"] == labels_manifest["days"][DAY]["git_commit"]     # that day's labels

    build_tables.main(["--split", "train", "--workers", "1"])          # nothing left to do
    assert f"{DAY} already on disk, skipped" in capsys.readouterr().out


def test_main_keeps_validation_days_complete(data):
    write_day(data / "frames" / "20250601.npz")                         # the first validation day
    build_labels.main(["--split", "validation", "--days", "20250601", "--workers", "1"])
    build_tables.main(["--split", "validation", "--workers", "1"])
    manifest = json.loads((data / "tables" / "validation" / "manifest.json").read_text())
    stats = manifest["days"]["20250601"]
    assert manifest["rules"]["negative_fraction"] == 1.0
    assert stats["negatives_kept"] == stats["negatives_seen"]


def test_main_refuses_the_test_split_and_a_split_without_labels(data):
    with pytest.raises(SystemExit, match="test days are opened only at the final evaluation"):
        build_tables.main(["--split", "test"])
    with pytest.raises(SystemExit, match="run scripts/build_labels.py --split validation first"):
        build_tables.main(["--split", "validation"])
    assert not (data / "tables").exists()


def test_main_builds_complete_test_tables_only_with_final_and_a_reason(data):
    write_day(data / "frames" / "20260601.npz")                         # the first test day
    build_labels.main(["--split", "test", "--days", "20260601", "--workers", "1",
                       "--final", "--reason", "final evaluation"])
    run = ["--split", "test", "--workers", "1"]
    with pytest.raises(SystemExit, match="test days are opened only at the final evaluation"):
        build_tables.main(run)
    with pytest.raises(SystemExit, match="--final needs --reason"):
        build_tables.main(run + ["--final"])
    with pytest.raises(SystemExit, match="--final is only for --split test"):
        build_tables.main(["--split", "train", "--final", "--reason", "a slip"])
    assert not (data / "tables").exists()

    final = run + ["--final", "--reason", "final evaluation"]
    build_tables.main(final)
    manifest = json.loads((data / "tables" / "test" / "manifest.json").read_text())
    stats = manifest["days"]["20260601"]
    assert manifest["rules"]["negative_fraction"] == 1.0                # complete, like validation days
    assert stats["negatives_kept"] == stats["negatives_seen"]
    opened = json.loads((data / "test_opened.json").read_text())
    assert [record["script"] for record in opened] == ["scripts/build_labels.py", "scripts/build_tables.py"]
    assert opened[1]["argv"] == final and opened[1]["reason"] == "final evaluation"


def test_main_refuses_labels_built_for_other_leads(data):
    path = data / "labels" / "train" / "manifest.json"
    labels_manifest = json.loads(path.read_text())
    labels_manifest["rules"]["leads"] = [3, 4, 5, 6]                    # 30-60 min, not 10-60
    path.write_text(json.dumps(labels_manifest))
    with pytest.raises(SystemExit, match="lead times"):
        build_tables.main(["--split", "train", "--workers", "1"])


def test_main_refuses_labels_built_with_another_storm_threshold(data):
    path = data / "labels" / "train" / "manifest.json"
    labels_manifest = json.loads(path.read_text())
    labels_manifest["rules"]["threshold_dbz"] = 40.0                    # settings.yaml says 35
    path.write_text(json.dumps(labels_manifest))
    with pytest.raises(SystemExit, match="different storm thresholds; rebuild the labels"):
        build_tables.main(["--split", "train", "--workers", "1"])
    assert not (data / "tables").exists()


def test_main_rebuilds_a_day_whose_labels_were_rebuilt(data, capsys):
    write_day(data / "frames" / "20220605.npz")                         # a second day with labels
    build_labels.main(["--split", "train", "--days", "20220605", "--workers", "1"])
    build_tables.main(["--split", "train", "--workers", "1"])
    path = data / "labels" / "train" / "manifest.json"
    tables_path = data / "tables" / "train" / "manifest.json"
    labels_manifest = json.loads(path.read_text())

    # DAY's labels are built again by a later commit, under the same rules: only DAY is rebuilt
    labels_manifest["git_commit"] = labels_manifest["days"][DAY]["git_commit"] = "a-later-label-run"
    path.write_text(json.dumps(labels_manifest))
    capsys.readouterr()
    build_tables.main(["--split", "train", "--workers", "1"])
    printed = capsys.readouterr().out
    assert f"{DAY} labels rebuilt since this table, rebuilding" in printed
    assert "20220605 already on disk, skipped" in printed and "Built 1 days" in printed
    assert json.loads(tables_path.read_text())["days"][DAY]["labels_git_commit"] == "a-later-label-run"

    build_tables.main(["--split", "train", "--workers", "1"])          # now both are up to date
    assert f"{DAY} already on disk, skipped" in capsys.readouterr().out


def test_main_stops_for_other_label_rules(data):
    build_tables.main(["--split", "train", "--workers", "1"])
    path = data / "labels" / "train" / "manifest.json"
    tables_path = data / "tables" / "train" / "manifest.json"
    labels_manifest = json.loads(path.read_text())

    # another label rule: the tables no longer match their labels
    labels_manifest["rules"]["tolerance_km"] = 5.0
    path.write_text(json.dumps(labels_manifest))
    with pytest.raises(SystemExit, match="changed: labels_rules"):
        build_tables.main(["--split", "train", "--workers", "1"])
    with pytest.raises(SystemExit, match="without --days"):
        build_tables.main(["--split", "train", "--days", DAY, "--workers", "1", "--overwrite"])
    build_tables.main(["--split", "train", "--workers", "1", "--overwrite"])
    manifest = json.loads(tables_path.read_text())
    assert manifest["rules"]["labels_rules"]["tolerance_km"] == 5.0 and list(manifest["days"]) == [DAY]
