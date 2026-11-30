"""Helpers shared by more than one test file: a fake S3, fake MRMS keys and a synthetic storm."""

from __future__ import annotations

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
