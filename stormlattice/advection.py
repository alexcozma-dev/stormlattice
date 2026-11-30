"""Step 3: motion field and the advection baseline (Lagrangian persistence).

    dR/dt + u dR/dx + v dR/dy = 0   =>   R(x, t + tau) = R(x - alpha(tau), t)

Uses pysteps: motion.get_method("LK") for (u, v), extrapolation.semilagrangian to step forward.
This forecast is Baseline 1 in the evaluation; persistence is Baseline 0.

Units: motion is in grid cells per frame (one frame = 10 min), shape (2, ny, nx), in pysteps order:
    motion[0]   along columns (x): positive = towards higher columns = eastward
    motion[1]   along rows (y): positive = towards higher rows = SOUTHWARD, because row 0 is the
                northern edge (grid.py). A storm moving north has motion[1] < 0.
No km here; grid.py owns those conversions.
"""

from __future__ import annotations

import numpy as np
from pysteps import motion as pysteps_motion  # renamed: `motion` is an argument name below
from pysteps.extrapolation import semilagrangian

from stormlattice import storms

# Optical flow tracks echoes. Everything below this (clear air at -32 dBZ, weak noise) and every
# NaN is set to this one value, so the only edges left to track are the edges of real echoes.
MOTION_FLOOR_DBZ = 10.0


def motion_field(frames: np.ndarray) -> np.ndarray:
    """Estimate the (2, ny, nx) motion field in grid cells per frame from a (t, ny, nx) dBZ stack.

    Needs t >= 2. NaN (no radar coverage) is allowed. Returns float32; all zeros when no frame
    has an echo above MOTION_FLOOR_DBZ. `frames` is not changed.
    """
    if frames.ndim != 3 or len(frames) < 2:
        raise ValueError(f"need a (t, ny, nx) stack with t >= 2, got shape {frames.shape}")
    # np.fmax ignores NaN, so this one call floors the weak values AND replaces NaN, in a new array
    floored = np.fmax(frames, MOTION_FLOOR_DBZ)
    if (floored == MOTION_FLOOR_DBZ).all():     # no echoes: nothing to track, so nothing moves
        return np.zeros((2, *frames.shape[1:]), dtype=np.float32)
    lucas_kanade = pysteps_motion.get_method("LK")
    return lucas_kanade(floored).astype(np.float32)


def extrapolate(field: np.ndarray, motion: np.ndarray, n_steps: int, interp_order: int = 1) -> np.ndarray:
    """Advect `field` forward along `motion`: frames 1..n_steps after it, (n_steps, ny, nx) float32.

    Semi-Lagrangian: each output frame is read from the original `field` at the total displacement
    so far, so the field is interpolated once per frame, not n_steps times over.
    Cells whose air came from outside the domain are NaN. NaN in `field` is allowed and moves
    with the flow. interp_order: 1 = bilinear (a cell is NaN if any cell it is interpolated from
    is NaN), 0 = nearest neighbour (values are copied, not mixed).
    """
    out = semilagrangian.extrapolate(field, motion, int(n_steps),   # pysteps wants a plain int
                                     outval=np.nan, allow_nonfinite_values=True,
                                     interp_order=interp_order)
    return out.astype(np.float32)


def advected_storm_masks(history: np.ndarray, n_steps: int, *, threshold_dbz: float) -> np.ndarray:
    """The storm mask of history[-1] carried to frames 1..n_steps after it: (n_steps, ny, nx) bool.

    history: (t, ny, nx) dBZ, t >= 2, ending at the issue time; the motion is estimated from it.
    This is the `advect` function of labels.label_day:
        functools.partial(advected_storm_masks, threshold_dbz=35)
    """
    motion = motion_field(history)
    # Nearest neighbour, not bilinear: bilinear averages a peak with its neighbours and pulls storm
    # edges below the threshold. The advected storms would shrink, and the real storm's edge would
    # then look like a storm that advection does not explain: a fake birth.
    advected = extrapolate(history[-1], motion, n_steps, interp_order=0)
    return storms.storm_mask(advected, threshold_dbz)
