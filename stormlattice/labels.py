"""
Birth labels on the grid, per 0.08 deg block and per lead time. No tracking.

A block is a birth at lead L (issue time t0) when all three hold:
    1. It holds storm cells (>= 35 dBZ) in the window [t0+L, t0+L+10 min]: at least 4 cells,
       persisting for two frames. (A cell is 0.02 deg; see grid.py.)
    2. It held none in the previous 20 minutes.
    3. It is not covered by the advected t0 storm mask, with a small tolerance so that motion
       errors do not become fake births.

So a birth is a storm that advection does not explain, which is also what the evaluation scores.
The label, the predicted rate and the lattice's birth footprint all use the same block.

The numbers (threshold, cells, frames, quiet window, tolerance) belong in settings.yaml.

To write: birth_labels.
"""
import numpy as np
from scipy.ndimage import distance_transform_edt

from stormlattice import grid, storms


def storm_in_window(counts, start, min_cells, persist_frames):
    """
    Blocks with at least `min_cells` storm cells in every frame of the window.

    counts: (t, by, bx) storm-cell counts per block (grid.block_count of the storm mask).
    The window is frames start, start + 1, ..., start + persist_frames - 1. Returns (by, bx) bool.
    """
    stop = start + persist_frames
    if start < 0 or stop > len(counts):
        raise ValueError(f"window [{start}, {stop}) is outside the {len(counts)} frames")
    window = counts[start:stop]                 # (persist_frames, by, bx)
    return (window >= min_cells).all(axis=0)    # True only if EVERY frame passes

def quiet_before(counts, start, quiet_frames):
    """
    Blocks with no storm cell in any of the `quiet_frames` frames just before `start`.

    Returns (by, bx) bool.
    """
    if start - quiet_frames < 0:
        raise ValueError(f"need {quiet_frames} frames before frame {start}")
    before = counts[start - quiet_frames:start]     #(quiet_frames, by, bx)
    return (before == 0).all(axis=0)

def frames_known(dbz):
    """(t,) bool: False for an all-NaN frame (no radar frame in the slot, or blank over the box)."""
    return ~np.isnan(dbz).all(axis=(1, 2))

def near_advected(advected, tolerance_km, k):
    """
    Blocks with any cell within `tolerance_km` of an advected storm cell: (by, bx) bool.

    advected: (ny, nx) bool, the t0 storm mask carried forward to one lead time.
    k: cells per block side (grid.CELLS_PER_BLOCK).
    """
    if not advected.any():          #nothing advected -> nothing explained
        return np.zeros(grid.block_count(advected, k).shape, dtype=bool)
    #distance from every cell to the nearest advected storm cell (EDT measures to the nearest 0)
    dist_km = distance_transform_edt(~advected, sampling=(grid.DY_KM, grid.DX_KM))
    return grid.block_count(dist_km <= tolerance_km, k) > 0

def evaluation_region(n_by, n_bx, margin_km, k):
    """
    (n_by, n_bx) bool: True for blocks lying at least `margin_km` inside the domain edge.

    Storms that drift in from outside the box can't reach these blocks within the lead time,
    so a storm appearing there really formed there. k: cells per block side.
    """
    rows = int(np.ceil(margin_km / (k * grid.DY_KM)))    # blocks to skip at the north and south edges
    cols = int(np.ceil(margin_km / (k * grid.DX_KM)))    # blocks to skip at the west and east edges
    region = np.zeros((n_by, n_bx), dtype=bool)
    region[rows:n_by - rows, cols:n_bx - cols] = True
    return region

def birth_labels(counts, known, t0, lead, advected, region, *, min_cells, persist_frames,
                 quiet_frames, tolerance_km, k, history_frames=2):
    """
    Birth label per block for issue frame `t0` and lead `lead` (in frames): (by, bx) float.

    1 = birth, 0 = no birth, NaN = not scored (outside `region`, or a frame we need is unknown).
    counts: (t, by, bx) storm-cell counts; known: (t,) bool from frames_known.
    advected: (persist_frames, ny, nx) bool, the t0 storms carried to each window frame.
    history_frames: frames before t0 the motion estimate uses; they must be known too.
    """
    start = t0 + lead                                       # first frame of the window
    first = min(t0 - history_frames, start - quiet_frames)  # earliest frame the label depends on
    stop = start + persist_frames
    if first < 0 or stop > len(counts) or not known[first:stop].all():
        return np.full(region.shape, np.nan)                # unknown is never "no birth"
    explained = np.zeros(region.shape, dtype=bool)
    for frame in advected:                                  # explained in ANY window frame
        explained |= near_advected(frame, tolerance_km, k)
    birth = (storm_in_window(counts, start, min_cells, persist_frames)
             & quiet_before(counts, start, quiet_frames) & ~explained)
    out = birth.astype(float)
    out[~region] = np.nan                                   # outside the region: not scored
    return out

def label_day(dbz, advect, leads, region, *, threshold_dbz, min_cells, persist_frames, quiet_frames, tolerance_km, k, history_frames=2):
    """
    Birth labels for every issue frame and lead of one storm day.

    dbz: (t, ny, nx) the day's frames. leads: lead times in frames, e.g. (3, 4, 5, 6).
    advect(history, n_steps): the storm mask of history[-1] carried to frames 1..n_steps after it,
    (n_steps, ny, nx) bool; history is dbz[t0 - history_frames : t0 + 1].
    Returns (t0s, leads, labels): (n,), (n,) int and (n, by, bx) float 32.
    """
    counts = grid.block_count(storms.storm_mask(dbz, threshold_dbz), k)
    known = frames_known(dbz)
    n_steps = max(leads) + persist_frames - 1                       # furthest frame any window reaches
    t0s, lead_list, out = [], [], []
    for t0 in range(history_frames, len(dbz) - n_steps):
        if not known[t0 - history_frames:t0 + 1].all():
            continue                                                # can't estimate motion, skip t0
        advected = advect(dbz[t0 - history_frames:t0 + 1], n_steps)
        for lead in leads:
            window = advected[lead - 1:lead - 1 + persist_frames]   # frames t0+lead, t0+lead+1
            out.append(birth_labels(counts, known, t0, lead, window, region,
                                    min_cells=min_cells, persist_frames=persist_frames,
                                    quiet_frames=quiet_frames, tolerance_km=tolerance_km, k=k,
                                    history_frames=history_frames))
            t0s.append(t0)
            lead_list.append(lead)
    return np.array(t0s), np.array(lead_list), np.array(out, dtype=np.float32)
