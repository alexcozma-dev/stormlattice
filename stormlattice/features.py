"""
Features at issue time t0 for the birth model: one row per block, per issue time, per lead.

Every feature is per 0.08 deg block, float32, in the fixed order FEATURE_NAMES. NaN means unknown:
no radar coverage is never filled with a value.

    static   dist_atlantic_km, dist_gulf_km   block mean of the cells' distance to each coast
             water_frac_5km, water_frac_20km  block mean of the cells' water fraction
             land_frac                        share of the block's cells that are land
             (geography.py computes these per cell)
    radar    max_dbz                 largest dBZ in the block at t0
             nbhd_max_dbz            largest dBZ within features.neighbourhood_km of the block's cells
             nbhd_max_trend          nbhd_max_dbz at t0 minus the same one frame earlier (dBZ per frame)
             dist_storm_km           km from the block to the nearest storm cell; 0 if it holds one.
                                     At most features.dist_cap_km, also when there is no storm at all
             storm_area_20km_km2     area of the storm cells within 20 km, mean over the block's cells
             storm_area_50km_km2     the same within 50 km (features.area_radii_km)
             echo_area_20km_km2      the same for cells at or above features.echo_dbz, within
                                     features.echo_radius_km
    clock    solar_hour_sin, solar_hour_cos   local solar time at the block centre, at the TARGET time
             day_of_year                      UTC date of the target time
    lead     lead_min                lead time L in minutes

The target time is the issue frame's own time plus the lead. Local solar time comes from UTC and
longitude, not from a time zone.

No leakage: the radar features use the frame at t0 and the one before it, never a later frame.

A block with no radar coverage at t0 (every cell NaN) has NaN for all radar features. A partly
covered block uses its covered cells. Storm and echo areas count covered cells only, so next to a
coverage gap or the domain edge they are lower bounds.

Sub-35 dBZ echoes are the strongest cheap predictor, so the radar features use the full
reflectivity range, not the storm mask alone.

Tables are written one file per storm day (data/tables/<YYYYMMDD>.npz), so a split is a list
of files. Validation and test days are kept complete; how training days are thinned is decided
in scripts/build_tables.py.

Distances and areas come from grid.py.

To write: the table for one storm day.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
from scipy import ndimage, signal

from stormlattice import geography, grid, storms

FEATURE_NAMES = [
    "dist_atlantic_km", "dist_gulf_km", "water_frac_5km", "water_frac_20km", "land_frac",
    "max_dbz", "nbhd_max_dbz", "nbhd_max_trend", "dist_storm_km",
    "storm_area_20km_km2", "storm_area_50km_km2", "echo_area_20km_km2",
    "solar_hour_sin", "solar_hour_cos", "day_of_year",
    "lead_min",
]
STATIC_NAMES = FEATURE_NAMES[:5]


def _blocks(a: np.ndarray, k: int) -> np.ndarray:
    """(ny, nx) -> (ny // k, k, nx // k, k): block row, row in block, block column, column in block."""
    ny, nx = a.shape
    if ny % k or nx % k:
        raise ValueError(f"shape {a.shape} does not split into {k} x {k} blocks")
    return a.reshape(ny // k, k, nx // k, k)


def _block_mean(a: np.ndarray, k: int) -> np.ndarray:
    """Mean over each k x k block, ignoring NaN: (ny // k, nx // k). NaN only if the whole block is NaN."""
    blocks = _blocks(np.asarray(a, dtype=float), k)
    known = ~np.isnan(blocks)
    total = np.where(known, blocks, 0.0).sum(axis=(1, 3))
    count = known.sum(axis=(1, 3))
    return np.divide(total, count, out=np.full(total.shape, np.nan), where=count > 0)


def static_blocks(geo: dict, k: int) -> dict[str, np.ndarray]:
    """The static features per block: STATIC_NAMES -> (by, bx) float32.

    geo: the per-cell features from geography.load. k: cells per block side.
    """
    out = {name: _block_mean(geo[name], k).astype(np.float32) for name in STATIC_NAMES[:4]}
    out["land_frac"] = _block_mean(geo["land_mask"], k).astype(np.float32)
    return out


def block_centre_lons(lons: np.ndarray, k: int) -> np.ndarray:
    """Longitude of each block centre, (nx // k,): the mean of the block's k cell-centre longitudes."""
    return np.asarray(lons).reshape(-1, k).mean(axis=1)


def solar_hour(time: datetime, lon_deg):
    """Local solar time in hours, 0..24: UTC plus one hour per 15 degrees east. lon_deg may be an array."""
    utc_hour = time.hour + time.minute / 60 + time.second / 3600
    return (utc_hour + np.asarray(lon_deg) / 15) % 24


def neighbourhood_max(frame: np.ndarray, radius_km: float) -> np.ndarray:
    """Per cell, the largest dBZ within radius_km: (ny, nx). NaN if no covered cell is that near."""
    # -inf never wins a maximum, so NaN cells and cells outside the domain are simply ignored
    filled = np.where(np.isnan(frame), -np.inf, frame)
    out = ndimage.maximum_filter(filled, footprint=geography.disk(radius_km),
                                 mode="constant", cval=-np.inf)
    out[np.isneginf(out)] = np.nan
    return out


def distance_to_storm_km(storm: np.ndarray, cap_km: float) -> np.ndarray:
    """Per cell, km to the nearest True cell of `storm`, at most cap_km: (ny, nx). cap_km if there is none."""
    if not storm.any():
        return np.full(storm.shape, float(cap_km))
    # The transform measures to the nearest False cell; sampling makes one step come out in km.
    dist_km = ndimage.distance_transform_edt(~storm, sampling=(grid.DY_KM, grid.DX_KM))
    return np.minimum(dist_km, cap_km)


def area_within_km2(mask: np.ndarray, radius_km: float, row_lats: np.ndarray) -> np.ndarray:
    """Per cell, the area in km2 of the True cells of `mask` within radius_km: (ny, nx).

    A sum of cell areas, not a cell count. Cells outside the domain add nothing.
    """
    area_km2 = mask * grid.cell_area_km2(row_lats)[:, None]
    out = signal.fftconvolve(area_km2, geography.disk(radius_km).astype(float), mode="same")
    # The FFT leaves noise of about 1e-12 km2, of either sign, where the answer is 0. Clip the
    # negative part; rounding to 0.001 km2 (one cell is over 4 km2) makes the zeros exactly 0.
    return np.round(np.clip(out, 0.0, None), 3)


def radar_blocks(now: np.ndarray, before: np.ndarray, row_lats: np.ndarray, k: int, cfg: dict) -> dict:
    """The radar features of one issue time, per block: name -> (by, bx).

    now, before: (ny, nx) dBZ at t0 and one frame earlier. row_lats: (ny,) latitude of each row of
    cells. cfg: see feature_stack. Blocks with no coverage in `now` are NaN in every feature.
    """
    covered = ~np.isnan(grid.block_max(now, k))                 # the block has at least one known cell
    nbhd_before = grid.block_max(neighbourhood_max(before, cfg["neighbourhood_km"]), k)
    nbhd_before[np.isnan(grid.block_max(before, k))] = np.nan   # the same rule one frame earlier
    storm = storms.storm_mask(now, cfg["threshold_dbz"])
    echo = storms.storm_mask(now, cfg["echo_dbz"])              # the same test at a lower threshold

    out = {
        "max_dbz": grid.block_max(now, k),
        "nbhd_max_dbz": grid.block_max(neighbourhood_max(now, cfg["neighbourhood_km"]), k),
        "dist_storm_km": _blocks(distance_to_storm_km(storm, cfg["dist_cap_km"]), k).min(axis=(1, 3)),
    }
    out["nbhd_max_trend"] = out["nbhd_max_dbz"] - nbhd_before  # NaN if either one is NaN
    for radius_km in cfg["area_radii_km"]:
        area_km2 = area_within_km2(storm, radius_km, row_lats)
        out[f"storm_area_{radius_km:g}km_km2"] = _block_mean(area_km2, k)
    out[f"echo_area_{cfg['echo_radius_km']:g}km_km2"] = _block_mean(
        area_within_km2(echo, cfg["echo_radius_km"], row_lats), k)
    return {name: np.where(covered, values, np.nan) for name, values in out.items()}


def feature_stack(dbz: np.ndarray, times: list, t0: int, leads_min, static: dict, row_lats: np.ndarray,
                  block_lons: np.ndarray, cfg: dict) -> np.ndarray:
    """Features for issue frame t0 and every lead: (len(leads_min), by, bx, len(FEATURE_NAMES)) float32.

    dbz: (t, ny, nx) and times: the frames' own UTC datetimes (archive.load_day). Only dbz[t0],
    dbz[t0 - 1] and times[t0] are read. leads_min: lead times in minutes.
    static: static_blocks(...). row_lats: (ny,) latitude of each row of cells. block_lons: (bx,)
    longitude of each block centre (block_centre_lons).
    cfg: the `features` section of settings.yaml plus threshold_dbz (storms.threshold_dbz).
    The radar features are computed once and repeated for every lead; the clock features and
    lead_min change with the lead. ValueError if t0 < 1 (the trend needs the frame before t0), or
    if the arguments are not on one grid of grid.CELLS_PER_BLOCK x grid.CELLS_PER_BLOCK blocks.
    """
    k = grid.CELLS_PER_BLOCK
    ny, nx = dbz.shape[1:]
    n_by, n_bx = ny // k, len(block_lons)
    static_shapes = {static[name].shape for name in STATIC_NAMES}
    if (ny, nx) != (n_by * k, n_bx * k) or len(row_lats) != ny or static_shapes != {(n_by, n_bx)}:
        raise ValueError(f"shapes do not fit one grid of {k} x {k} blocks: dbz frames {ny} x {nx}, "
                         f"row_lats {len(row_lats)}, block_lons {len(block_lons)}, "
                         f"static {sorted(static_shapes)}")
    if not 1 <= t0 < len(dbz):
        raise ValueError(f"t0 = {t0}: need 1 <= t0 < {len(dbz)}, the trend uses the frame before t0")
    columns = {name: static[name] for name in STATIC_NAMES}
    columns.update(radar_blocks(dbz[t0], dbz[t0 - 1], row_lats, k, cfg))
    for name in ("solar_hour_sin", "solar_hour_cos", "day_of_year", "lead_min"):
        columns[name] = None                                    # filled in per lead below
    # The area features carry their radius in the name, so the settings must match FEATURE_NAMES.
    unnamed = sorted(set(columns) ^ set(FEATURE_NAMES))
    if unnamed:
        raise ValueError(f"features in settings.yaml and FEATURE_NAMES disagree on: {', '.join(unnamed)}")

    out = np.empty((len(leads_min), n_by, n_bx, len(FEATURE_NAMES)), dtype=np.float32)
    for i, lead_min in enumerate(leads_min):
        target = times[t0] + timedelta(minutes=float(lead_min))     # float: timedelta refuses NumPy ints
        angle = 2 * np.pi * solar_hour(target, block_lons) / 24     # (bx,): the same down a column
        columns["solar_hour_sin"], columns["solar_hour_cos"] = np.sin(angle), np.cos(angle)
        columns["day_of_year"] = target.timetuple().tm_yday
        columns["lead_min"] = lead_min
        for j, name in enumerate(FEATURE_NAMES):
            out[i, :, :, j] = columns[name]
    return out
