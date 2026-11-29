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

def storm_in_window(counts, start, min_cells, persist_frames):
    """
    Blocks with at least `min_cells` storm cells in every frame of the window.

    counts: (t, by, bx) storm-cell counts per block (grid.block_count of the storm mask).
    The window is frames start, start + 1, ..., start + persist_frames - 1. Returns (by, bx) bool.
    """
    stop = start + persist_frames
    if start < 0 or stop < len(counts):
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
