"""Helpers shared by more than one test file: a fake S3, fake MRMS keys, a synthetic storm and storm day,
hand-made feature tables, small birth-model settings, a tiny trained birth model, and capture from
a full sort."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np

from stormlattice.features import FEATURE_NAMES

FOLDER = "noaa-mrms-pds/CONUS/MergedReflectivityQCComposite_00.50"


def key(date, hhmmss):
    """A fake MRMS key with the real naming pattern."""
    return f"{FOLDER}/{date}/MRMS_MergedReflectivityQCComposite_00.50_{date}-{hhmmss}.grib2.gz"


class FakeFS:
    """Stands in for S3 in tests: a dict of folder -> list of entries."""

    def __init__(self, tree):
        self.tree = tree

    def ls(self, path):
        return self.tree.get(path, [])


def blob(ny, nx, row, col):
    """One (ny, nx) dBZ frame: clear air (-32) with a Gaussian echo peaking at 50 dBZ at (row, col).

    It is at or above 35 dBZ within 3.8 cells of the centre: a storm of 45 cells.
    """
    r, c = np.mgrid[0:ny, 0:nx]
    return -32.0 + 82.0 * np.exp(-((r - row) ** 2 + (c - col) ** 2) / (2 * 6.0 ** 2))


# One synthetic storm day on a 60 x 80 grid (15 x 20 blocks), for the label and table builders.
START_UNIX = int(datetime(2022, 6, 1, 10, tzinfo=timezone.utc).timestamp())    # storm day 20220601
# The label rules of settings.yaml, but for the small grid: an 8 km margin leaves blocks [1:14, 2:18].
RULES = {"threshold_dbz": 35.0, "min_cells": 4, "persist_frames": 2, "quiet_frames": 2,
         "leads": [1, 2, 3, 4, 5, 6], "tolerance_km": 10.0, "k": 4, "margin_km": 8.0,
         "region_shape": [15, 20], "cadence_min": 10}


def write_day(path):
    """Write a 20-frame storm day file and return its dbz: one storm crossing the grid at
    2 columns per frame, and one that forms at frame 10 at cell (45, 30), which is block (11, 7).
    Frame times are 38 s after each 10-minute mark, like real MRMS frames.
    """
    dbz = np.stack([blob(60, 80, 15, 15 + 2 * i) for i in range(20)])
    dbz[10:] = np.maximum(dbz[10:], blob(60, 80, 45, 30))
    dbz = dbz.astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, dbz=dbz, times_unix=START_UNIX + 600 * np.arange(20) + 38)
    return dbz


# Hand-made feature tables for the scripts that read them (train_birth, evaluate), and birth-model
# settings that train in a second.
TABLE_LEADS_MIN = [10, 20, 30, 40, 50, 60]
# Small and fast, with every 3rd train day (the last of the three) for early stopping.
MODEL_PARAMS = {"max_depth": 3, "learning_rate": 0.2, "n_estimators": 100, "early_stopping_rounds": 10,
                "min_child_weight": 1, "subsample": 0.8, "colsample_bytree": 0.8, "device": "cpu",
                "early_stop_every_nth_day": 3, "calibration_bins": 20, "climatology_prior_rows": 100}


def write_tables(data, split, days, negative_fraction, features_cfg=None):
    """Hand-made tables and their manifest for one split, in the format of scripts/build_tables.py.

    Births depend on one feature only, max_dbz: the higher, the likelier (about 12% of all rows).
    With negative_fraction < 1 the no-birth rows are thinned and weighted like real train tables.
    """
    folder = data / "tables" / split
    folder.mkdir(parents=True)
    rows = {}
    for day in days:
        rng = np.random.default_rng(int(day))
        n = 6000
        x = rng.normal(size=(n, len(FEATURE_NAMES))).astype(np.float32)
        max_dbz = x[:, FEATURE_NAMES.index("max_dbz")]
        y = (rng.random(n) < 1 / (1 + np.exp(-(3 * max_dbz - 4)))).astype(np.int8)
        keep = (y == 1) | (rng.random(n) < negative_fraction)
        table = {"X": x, "y": y, "w": np.where(y == 1, 1.0, 1.0 / negative_fraction).astype(np.float32),
                 "t0_slot": rng.integers(2, 130, n).astype(np.int16),
                 "lead_min": rng.choice(TABLE_LEADS_MIN, n).astype(np.int16),
                 "block_row": rng.integers(0, 15, n).astype(np.int16),
                 "block_col": rng.integers(0, 20, n).astype(np.int16)}
        np.savez_compressed(folder / f"{day}.npz", **{name: a[keep] for name, a in table.items()})
        rows[day] = {"rows": int(keep.sum())}
    rules = {"feature_names": FEATURE_NAMES, "features": features_cfg or {"neighbourhood_km": 20},
             "negative_fraction": negative_fraction,
             "labels_rules": {"leads": [1, 2, 3, 4, 5, 6], "cadence_min": 10, "region_shape": [15, 20]}}
    (folder / "manifest.json").write_text(json.dumps(
        {"rules": rules, "git_commit": f"commit-of-the-{split}-tables", "days": rows}))


def train_tiny_model(tmp_path, monkeypatch):
    """Train the birth model on hand-made tables with scripts/train_birth.py; returns its artifacts folder.

    The folder holds model.json, calibration.npz, climatology.npz and report.json. The model has
    learned one thing: the higher max_dbz, the likelier a birth. On a radar frame that means
    almost 0 in clear air (-32 dBZ) and a high probability wherever there is an echo.
    Leaves STORM_DATA_DIR set to a folder of its own; set it again afterwards if the test needs one.
    """
    from scripts import train_birth  # here, not at the top: most test files never train a model

    data, artifacts = tmp_path / "tiny_model_data", tmp_path / "artifacts" / "birth"
    monkeypatch.setenv("STORM_DATA_DIR", str(data))
    monkeypatch.setattr(train_birth, "model_settings", lambda settings: dict(MODEL_PARAMS))
    monkeypatch.setattr(train_birth, "ARTIFACTS_DIR", artifacts)
    write_tables(data, "train", ["20220601", "20220603", "20220605"], 0.5)
    write_tables(data, "validation", ["20250601", "20250603"], 1.0)
    train_birth.main([])
    return artifacts


def exact_capture(p, y, top_fraction):
    """Share of births in the top_fraction of rows by p, from a full sort. Rows that share the
    boundary probability are taken in proportion, as if in random order."""
    wanted = top_fraction * len(p)
    _, count = np.unique(-p, return_counts=True)            # the rows of each probability, highest first
    births = np.add.reduceat(y[np.argsort(-p, kind="stable")].astype(float), np.cumsum(count) - count)
    above = np.cumsum(count) - count
    share = np.clip((wanted - above) / count, 0, 1)
    return (share * births).sum() / y.sum()
