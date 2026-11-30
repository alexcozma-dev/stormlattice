"""Helpers shared by more than one test file: a fake S3, fake MRMS keys, a synthetic storm and storm day."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np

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
