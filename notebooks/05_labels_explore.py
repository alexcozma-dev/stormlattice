import warnings
import numpy as np
from stormlattice import grid, storms, labels
warnings.simplefilter("error")          # any warning becomes a crash, so we'd see it

dbz = np.full((2, 4, 8), -32.0)         # 2 frames, 4 x 8 cells -> 1 x 2 blocks of 4 x 4
dbz[0, 0:2, 0:2] = 40.0                 # frame 0: a 2 x 2 storm in the LEFT block
dbz[1, 1:3, 4:7] = 50.0                 # frame 1: a 2 x 3 storm in the RIGHT block
dbz[1, 3, 0] = np.nan                   # frame 1: one cell with no radar coverage

mask = storms.storm_mask(dbz, 35.0)
print("mask shape  :", mask.shape, mask.dtype)
print("NaN cell    :", mask[1, 3, 0])
counts = grid.block_count(mask, 4)
print("count shape :", counts.shape)
print("frame 0     :", counts[0])
print("frame 1     :", counts[1])

# --- chunk 2: window and quiet rules ---

#6 frames, 1 x 3 blocks; each number is the storm-cell count in that block
counts = np.zeros((6, 1, 3), dtype=int)
counts[4:6, 0, 0] = 5       # block A: 5 cells in frames 4 and 5 (quiet before)
counts[4, 0, 1] = 5         # block B: 5 cells in frame 4 only
counts[3:6, 0, 2] = 5       # block C: storm in frames 3, 4, 5 (already there before)

storm = labels.storm_in_window(counts, start=4, min_cells=4, persist_frames=2)
quiet = labels.quiet_before(counts, start=4, quiet_frames=2)
print("storm in window:", storm)
print("quiet before   :", quiet)
print("both           :", storm & quiet)
print("negative slice :", counts[-2:4].shape)   #why the guard exists

# --- chunk 3: unknown frames and the advection tolerance ---
dbz = np.full((3, 8, 12), -32.0)
dbz[1] = np.nan                             # frame 1: blank (unknown)
dbz[2, 0, 0] = np.nan                       # frame 2: one NaN cell is still a known frame
print("frames known   :", labels.frames_known(dbz))

advected = np.zeros((8, 12), dtype=bool)    # 8 x 12 cells -> 2 x 3 blocks
advected[0, 0] = True                       # one advected storm cell, top-left corner
print("near, 0 km     :", labels.near_advected(advected, 0.0, 4).astype(int).tolist())
print("near, 10 km    :", labels.near_advected(advected, 10.0, 4).astype(int).tolist())
print("near, nothing  :", labels.near_advected(np.zeros((8, 12), bool), 10.0, 4).astype(int).tolist())
print("DY, DX km      :", round(grid.DY_KM, 3), round(grid.DX_KM, 3))

# --- chunk 4: evaluation region on the real block grid (90 x 114) ---
k = grid.CELLS_PER_BLOCK
region = labels.evaluation_region(90, 114, 72, k)
print("block size km  :", round(k * grid.DY_KM, 2), "x", round(k * grid.DX_KM, 2))
print("region shape   :", region.shape, " scored blocks:", region.sum())
rows = np.flatnonzero(region.any(axis=1))           # indices of rows with any True
cols = np.flatnonzero(region.any(axis=0))
print("first/last row :", rows[0], rows[-1], " first/last col:", cols[0], cols[-1])
print("north margin km:", round(cols[0] * k * grid.dx_km(31.0), 1), " (narrowest blocks, at 31 N)")

# --- chunk 5: birth_labels on a tiny synthetic day ---
# 10 frames, 8 x 16 cells -> 2 x 4 blocks of 4 x 4 cells
dbz = np.full((10, 8, 16), -32.0)
dbz[6:8, 0:2, 0:2] = 45.0        # block (0,0): new 2 x 2 storm in frames 6-7
dbz[6:8, 0:2, 4:6] = 45.0        # block (0,1): new storm, but advection put one there
dbz[3:8, 4:6, 0:2] = 45.0        # block (1,0): storm since frame 3, so not quiet
dbz[6:8, 4:6, 12:14] = 45.0      # block (1,3): new storm, outside the region

counts = grid.block_count(storms.storm_mask(dbz, 35.0), 4)
known = labels.frames_known(dbz)
advected = np.zeros((2, 8, 16), dtype=bool)
advected[:, 0, 5] = True         # the advected t0 storm sits inside block (0,1)
region = np.ones((2, 4), dtype=bool)
region[1, 3] = False

rules = dict(min_cells=4, persist_frames=2, quiet_frames=2, tolerance_km=0.0, k=4)
out = labels.birth_labels(counts, known, 3, 3, advected, region, **rules)
print("labels t0=3, lead=3:\n", out)

dbz[2] = np.nan                  # now frame 2 is blank: the motion history is incomplete
out = labels.birth_labels(counts, labels.frames_known(dbz), 3, 3, advected, region, **rules)
print("frame 2 blank      :", np.isnan(out).all())

# --- chunk 6: label a whole (tiny) day, with persistence standing in for advection ---

def persistence(history, n_steps):
    """Stand-in for advection: the t0 storm mask, unchanged, at every future frame."""
    mask = storms.storm_mask(history[-1], 35.0)
    return np.repeat(mask[None], n_steps, axis=0)       # (n_steps, ny, nx)

dbz = np.full((20, 8, 16), -32.0)       # 20 frames, 2 x 4 blocks
dbz[10:14, 0:2, 0:2] = 45.0             # one storm forms in block (0, 0) at frame 10, lasts 4 frames
dbz[15] = np.nan                        # one blank frame
region = np.ones((2, 4), dtype=bool)
rules = {"threshold_dbz": 35.0, "min_cells": 4, "persist_frames": 2, "quiet_frames": 2,
         "tolerance_km": 0.0, "k": 4}

t0s, leads, y = labels.label_day(dbz, persistence, (3, 4, 5, 6), region, **rules)
print("rows, label shape :", len(t0s), y.shape, y.dtype)
births = y[:, 0, 0] == 1
print("births at (t0, lead):", list(zip(t0s[births].tolist(), leads[births].tolist())))
print("all-NaN rows        :", int(np.isnan(y).all(axis=(1, 2)).sum()))
