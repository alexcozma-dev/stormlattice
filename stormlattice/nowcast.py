"""The replay nowcast: birth probabilities per block and lead, and an ensemble of storm masks.

    birth_probabilities   calibrated birth probability per 0.08 deg block (about 8 km) and lead
    ensemble_states       M possible futures: the advected t0 storms plus random births
    births_near_route     the blocks near the route where a birth is most likely
    rng_for               the random generator of one issue time, fixed by (storm day, slot)

This is "advection + births": the step before the lattice (lattice.py), without storm deaths.
The masks go to route.route_risk as they are.

What the ensemble leaves out, on purpose and said on the route card:
    Leads are drawn independently. A block gets one draw per lead with that lead's probability,
        so the chance that it is born by lead i is 1 - product of (1 - p) over the leads up to i.
        In the labels a block that was just born cannot be born again 10 minutes later (it must
        have been quiet), so independent draws put the chance of "born at some lead" a little high.
    Births do not move or decay. A block born at lead i is a storm, all of its cells, in every
        later frame, in the same place. The label's window opens at t0 + L, so the birth is drawn
        into the frame at t0 + L.
    Existing storms do not decay. The t0 storm mask is carried along the motion field
        (advection.advected_storm_masks) and never dies; the survival table is not used yet.
So the risk leans high at the longer leads: storms are added and none is taken away.

Units: probabilities are 0..1 per block and lead; leads in minutes; distances in km.
Shapes: blocks (by, bx), cells (ny, nx) = (by * k, bx * k), row 0 north.
"""

from __future__ import annotations

import numpy as np
import xgboost

from stormlattice import birth_model, features
from stormlattice.birth_model import Calibrator


def rng_for(day: str, t0: int) -> np.random.Generator:
    """The random generator for issue slot t0 of storm day `day` (YYYYMMDD).

    Seeded by both, so a rebuild draws the same members and every issue time has its own.
    """
    return np.random.default_rng([int(day), t0])


def birth_probabilities(dbz: np.ndarray, times: list, t0: int, static: dict, row_lats: np.ndarray,
                        block_lons: np.ndarray, cfg: dict, booster: xgboost.Booster,
                        calibrator: Calibrator, leads_min, region: np.ndarray) -> np.ndarray:
    """Calibrated birth probability for issue frame t0, per lead and block: (L, by, bx) float32.

    dbz, times, t0, static, row_lats, block_lons, cfg: as for features.feature_stack, which reads
    only the frames t0 and t0 - 1. leads_min: the L lead times in minutes. region: (by, bx) bool,
    labels.evaluation_region; blocks outside it are NaN, because the model was never trained or
    scored there. Entry [i] is the probability of a birth in the window that opens at
    t0 + leads_min[i].
    """
    stack = features.feature_stack(dbz, times, t0, leads_min, static, row_lats, block_lons, cfg)
    n_leads, n_by, n_bx, n_features = stack.shape
    p_raw = birth_model.predict_birth(booster, stack.reshape(-1, n_features))
    p = calibrator.predict(p_raw).astype(np.float32).reshape(n_leads, n_by, n_bx)
    p[:, ~region] = np.nan
    return p


def ensemble_states(storm_t0: np.ndarray, advected: np.ndarray, p_birth: np.ndarray, n_members: int,
                    rng: np.random.Generator, k: int) -> np.ndarray:
    """Storm masks of n_members possible futures: (L + 1, M, ny, nx) bool, True = storm cell.

    storm_t0: (ny, nx) bool, the observed storm mask at the issue time. advected: (L, ny, nx) bool,
    that mask carried to each of the L leads. p_birth: (L, by, bx) birth probability per lead and
    block (birth_probabilities); NaN counts as 0. k: cells per block side.
    Frame 0 is storm_t0 in every member. Frame i is advected[i - 1] or a block this member has
    born at a lead up to i. See the module docstring for what that leaves out.
    """
    n_leads, n_by, n_bx = p_birth.shape
    if advected.shape != (n_leads, n_by * k, n_bx * k) or storm_t0.shape != advected.shape[1:]:
        raise ValueError(f"shapes do not fit: storm_t0 {storm_t0.shape}, advected {advected.shape}, "
                         f"p_birth {p_birth.shape} with {k} x {k} cells per block")
    p = np.nan_to_num(p_birth, nan=0.0)
    born = rng.random((n_leads, n_members, n_by, n_bx)) < p[:, None]    # one draw per lead, member, block
    born_so_far = np.logical_or.accumulate(born, axis=0)                 # a birth stays for the later leads
    states = np.empty((n_leads + 1, n_members, n_by * k, n_bx * k), dtype=bool)
    states[0] = storm_t0
    # every cell of a born block is a storm cell
    states[1:] = born_so_far.repeat(k, axis=2).repeat(k, axis=3)
    states[1:] |= advected[:, None]
    return states


def births_near_route(p_birth: np.ndarray, leads_min, route_km: np.ndarray, buffer_km: float,
                      n_max: int = 3) -> list[dict]:
    """The blocks within buffer_km of the route where a birth is most likely, likeliest first.

    p_birth: (L, by, bx) from birth_probabilities. route_km: (by, bx) km from each block to the
    route (route.block_distance_km). Each block counts once, with its highest probability over
    the leads and the lead that has it (the earliest on a tie). At most n_max blocks; blocks
    with no probability (NaN at every lead) are left out. Each entry is
    {"block_row", "block_col", "p", "lead_min", "km_to_route"}.
    """
    known = ~np.isnan(p_birth).all(axis=0)
    filled = np.where(np.isnan(p_birth), -1.0, p_birth)         # NaN never wins the maximum
    best_lead, p_max = filled.argmax(axis=0), filled.max(axis=0)
    rows, cols = np.nonzero(known & (route_km <= buffer_km))
    # likeliest first; among equal probabilities the nearer block, then row and column
    order = sorted(zip(-p_max[rows, cols], route_km[rows, cols], rows, cols))[:n_max]
    return [{"block_row": int(r), "block_col": int(c), "p": round(float(-neg_p), 6),
             "lead_min": int(leads_min[best_lead[r, c]]), "km_to_route": round(float(km), 1)}
            for neg_p, km, r, c in order]
