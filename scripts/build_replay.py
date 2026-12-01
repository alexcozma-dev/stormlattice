"""Build the replay files for one storm day, for the page in web/.

    python scripts/build_replay.py 20220601

Reads data/frames/<YYYYMMDD>.npz (archive.load_day) and writes:

    web/replay/<YYYYMMDD>/
      obs_<HHMM>.png    observed reflectivity, one per frame, named by the frame's own UTC time.
                        Transparent below 15 dBZ and where there is no radar coverage. Rows are
                        evenly spaced in Web Mercator y (overlay.py), so the page can place the
                        image by its bounds.
      route_<HHMM>.json the route card for that issue time, one per slot (route.route_card).
                        "method" says what made it. A forecast method carries the route risk,
                        its green / amber / red level and the departure window (risk for each
                        departure in route.departures_min); "persistence" carries none of those.
                        Buffer and thresholds are risk.* in settings.yaml.
      birth_<HHMM>_<L>.png  with the birth model only: the birth probability per block issued at
                        that time for lead L minutes, as an image like obs_<HHMM>.png. Transparent
                        below 0.1% and outside the evaluation region (overlay.birth_rgba).
      index.json        mode, storm day, split, bounds, frame times and file names, colour
                        legend, corridor endpoints from settings.yaml. With the birth model also
                        "birth_legend", per frame "births" (lead in minutes -> file name, or null),
                        and "model" (the commit it was trained at and its scores)
      briefing.json     a labelled placeholder, shown when the day has no briefings
                        (scripts/build_briefings.py writes those, after this script)
    web/replay/days.json   the storm days that have a replay folder

A slot with no radar frame (all NaN) gets no PNG; index.json lists it with "obs": null.

The forecast route card: "advection+births"
    Built when artifacts/birth/model.json and calibration.npz exist (scripts/train_birth.py), for
    every slot whose own frame and the two before it are there (the motion needs them, as in the
    labels). For such an issue time t0:
        nowcast.birth_probabilities     calibrated birth probability per block and lead
        advection.advected_storm_masks  the t0 storms carried to +10 .. +60 min
        nowcast.ensemble_states         forecast.ensemble_members futures (200): the advected storms
                                        plus random births, seeded by (day, slot)
        route.route_risk                per departure of route.departures_min, the share of members
                                        in which the flight meets a storm within risk.buffer_km
    The card has the risk, the level from risk.green_below / red_above (still placeholders), the
    departure window, "label" (what the ensemble leaves out, see nowcast.py), "storm_cells_near_route"
    (storm cells within the buffer at t0) and "births_near_route": up to 3 blocks within the buffer
    with the highest birth probability over the leads.
    With no radar coverage (NaN) within the buffer at t0 the card is "unavailable".

Every other slot, and every slot when there is no model, gets the persistence BASELINE:
the storm mask at the issue time (storms.threshold_dbz or more), held fixed for the whole flight.
That is one fixed picture of where storms are, not a forecast, so the file has "method":
"persistence", "level": "observed" and "storms_near_route": true or false. It has no risk
percentage, no green / amber / red and no departure window, and the page shows none. Every
route file says so in "label" and "note". A slot with no frame, or with no radar coverage (NaN)
within the buffer of the route, gets level "unavailable": no coverage is not clear air.

A rebuild writes index.json without "briefings": briefings describe the route cards they were
written from, so run scripts/build_briefings.py again (unchanged facts come from the LLM cache).

Test days: the script refuses a day in the test or replay list of config/days.yaml unless
--allow-test-day is given. Test days are looked at once, at the end. Develop on a train day.
A run with --allow-test-day on such a day adds a record to data/test_opened.json
(jobs.log_test_opening), once nothing can refuse it any more.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import xgboost
import yaml
from matplotlib import image as mpl_image

from stormlattice import (
    advection,
    archive,
    features,
    geography,
    grid,
    labels,
    mrms,
    nowcast,
    overlay,
    route,
    storms,
)
from stormlattice.birth_model import Calibrator
from stormlattice.config import data_dir, settings
from stormlattice.jobs import git_commit, log_test_opening

REPO_ROOT = Path(__file__).resolve().parents[1]
DAYS_FILE = REPO_ROOT / "config" / "days.yaml"
REPLAY_DIR = REPO_ROOT / "web" / "replay"
ARTIFACTS_DIR = REPO_ROOT / "artifacts" / "birth"
GEOGRAPHY_PATH = REPO_ROOT / "artifacts" / "geography.npz"
HELD_OUT = ("test", "replay")       # lists in days.yaml that must not be looked at early
FORECAST_METHOD = "advection+births"
OPENING_REASON = "replay build for a held-out day"
HISTORY_FRAMES = 2                  # frames before t0 that the motion estimate needs, as in labels.label_day

PLACEHOLDER_BRIEFING = (
    "Placeholder text. No language model wrote this and it describes no real weather. "
    "Once the LLM is connected, this panel will show a short briefing in which every claim "
    "cites a source and every number comes from code."
)

BASELINE_LABEL = "baseline: persistence, not a forecast"
# One sentence, shown on the card: what the ensemble leaves out (stormlattice/nowcast.py).
FORECAST_LABEL = ("Advection plus learned births, {members} members: existing storms move with the radar "
                  "motion and never decay, a new storm fills its whole 0.08 deg block (about 8 km) from its "
                  "lead time on without moving or decaying, and each lead time is drawn independently.")


def iso_utc(t: datetime) -> str:
    """A UTC datetime as text, e.g. 2022-06-01T18:00:38Z."""
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def hex_colour(rgb) -> str:
    """An (r, g, b) triple of 0..255 as CSS text, e.g. #fdf802."""
    r, g, b = (int(c) for c in rgb)
    return f"#{r:02x}{g:02x}{b:02x}"


def split_of(day: str) -> str | None:
    """The list in config/days.yaml that holds `day`, or None if no list does."""
    days = yaml.safe_load(DAYS_FILE.read_text())
    for split, members in days.items():
        if day in (members or []):
            return split
    return None


def write_json(path: Path, content: dict) -> None:
    path.write_text(json.dumps(content, indent=1) + "\n")


def persistence_route_card(frame: np.ndarray, t: datetime, corridor, cells: np.ndarray,
                           threshold_dbz: float, risk_cfg: dict, departures_min: list[int]) -> dict:
    """
    The route card for one issue time, from the persistence baseline: the content of route_<HHMM>.json.

    frame is the observed reflectivity (ny, nx) at the issue time t; corridor and cells come from
    route.sample_route and route.route_cells. risk_cfg is risk.* from settings.yaml and
    departures_min is route.departures_min: the departures, in minutes after t.
    """
    buffer_km = risk_cfg["buffer_km"]
    near = route.footprint(cells, buffer_km, frame.shape)
    usable = not np.isnan(frame[near]).any()        # also False for a slot with no frame at all

    # One frame, held fixed: T = 1, and arrival_steps with no gap limit always picks it.
    # NaN compares False, so it is never a storm cell.
    # TODO: use storms.storm_mask once it is written; this is the rule in its docstring.
    storm = (frame >= threshold_dbz)[None]

    def risk_at(offset_min):
        if not usable:
            return None
        steps = route.arrival_steps([t], t + timedelta(minutes=offset_min), corridor.flight_min)
        return route.route_risk(storm, cells, steps, buffer_km)

    # The window is computed the same way for every method; route.route_card decides what a
    # method may report. For "persistence" that is only whether storms are near the route now.
    # In a replay the issue time is the frame's own time, so the data is 0 minutes old.
    window = route.departure_window(risk_at, departures_min)
    card = route.route_card("persistence", t, window, risk_cfg["green_below"], risk_cfg["red_above"],
                            data_age_min=0.0, max_data_age_min=risk_cfg["max_data_age_min"])
    card.update({
        "label": BASELINE_LABEL,
        "note": (f"Persistence holds the {t:%H:%M} UTC storm mask fixed: it shows where storms are now, "
                 "not where they will be. It cannot see new storms form, so 'no' does not mean the "
                 "route will stay clear."),
        "storm_threshold_dbz": threshold_dbz,
        "buffer_km": buffer_km,
        "route_km": round(float(corridor.dist_km[-1]), 1),
        "flight_min": round(float(corridor.flight_min[-1]), 1),
    })
    return card


def grid_inputs(settings):
    """What features.feature_stack needs to know about the box in settings.yaml.

    Returns (static, row_lats, block_lons), as scripts/build_tables.py makes them for training.
    """
    box = settings["grid"]
    row_lats, lons = geography.cell_centres(box["lat_min"], box["lat_max"], box["lon_min"], box["lon_max"])
    static = features.static_blocks(geography.load(GEOGRAPHY_PATH), grid.CELLS_PER_BLOCK)
    return static, row_lats, features.block_centre_lons(lons, grid.CELLS_PER_BLOCK)


def load_birth_model():
    """(booster, calibrator) from artifacts/birth/, or None if model.json or calibration.npz is not there."""
    model_path, calibration_path = ARTIFACTS_DIR / "model.json", ARTIFACTS_DIR / "calibration.npz"
    if not (model_path.exists() and calibration_path.exists()):
        return None
    booster = xgboost.Booster(model_file=model_path)
    if booster.feature_names is not None and booster.feature_names != features.FEATURE_NAMES:
        raise SystemExit(f"{model_path} was trained on other features than this code computes "
                         "(features.FEATURE_NAMES). Retrain it or check out its commit.")
    return booster, Calibrator.from_npz(calibration_path)


def model_summary():
    """index.json's "model": the commit the model was trained at and its scores, from the reports
    next to it. None without report.json. The test scores are there only once
    scripts/evaluate.py has written test_report.json. All of them are for the core group, leads
    30-60 min: test_capture1_core and test_capture1_clim (the share of births in the top 1% of rows
    by the calibrated model and by the climatology), capture1_interval95 (the model's), test_auc_core
    (the model's ROC AUC), test_bss_core with interval95 (Brier skill against the climatology), and
    test_days.
    """
    report_path, test_path = ARTIFACTS_DIR / "report.json", ARTIFACTS_DIR / "test_report.json"
    if not report_path.exists():
        return None
    report = json.loads(report_path.read_text())
    summary = {"trained_commit": report["git_commit"],
               "validation_bss_raw": report["scores"]["overall"]["bss_raw_vs_climatology"]}
    if test_path.exists():
        test = json.loads(test_path.read_text())
        core = test["scores"]["core"]
        summary.update({"test_capture1_core": core["capture_top1_calibrated"],
                        "test_capture1_clim": core["capture_top1_climatology"],
                        "capture1_interval95": core["capture_top1_calibrated_interval95"],
                        "test_auc_core": core["auc_calibrated"],
                        "test_bss_core": core["bss_calibrated_vs_climatology"],
                        "interval95": core["bss_calibrated_vs_climatology_interval95"],
                        "test_days": test["days"]["scored"]})
    return summary


def forecast_route_card(states: np.ndarray, frame: np.ndarray, t: datetime, leads_min: list[int],
                        p_birth: np.ndarray, corridor, cells: np.ndarray, route_km: np.ndarray,
                        threshold_dbz: float, risk_cfg: dict, departures_min: list[int]) -> dict:
    """
    The route card for one issue time from the advection + births ensemble: the content of route_<HHMM>.json.

    states: (L + 1, M, ny, nx) storm masks from nowcast.ensemble_states, for the issue time t and
    each lead of leads_min. frame: the observed reflectivity (ny, nx) at t. p_birth: (L, by, bx)
    from nowcast.birth_probabilities. route_km: route.block_distance_km. The rest as for
    persistence_route_card.
    """
    buffer_km = risk_cfg["buffer_km"]
    near = route.footprint(cells, buffer_km, frame.shape)
    usable = not np.isnan(frame[near]).any()        # no coverage near the route is not clear air
    # The forecast frames are valid at the issue time plus each lead; the real later frames and
    # their times do not exist yet at t.
    frame_times = [t + timedelta(minutes=lead) for lead in (0, *leads_min)]
    # An arrival is at most half a step from a frame, unless it lies past the last lead.
    max_gap_min = (leads_min[1] - leads_min[0]) / 2 if len(leads_min) > 1 else leads_min[0] / 2

    def risk_at(offset_min):
        if not usable:
            return None
        steps = route.arrival_steps(frame_times, t + timedelta(minutes=offset_min), corridor.flight_min,
                                    max_gap_min)
        if steps.min() < 0:         # the flight ends after the last forecast frame
            return None
        return route.route_risk(states, cells, steps, buffer_km)

    window = route.departure_window(risk_at, departures_min)
    card = route.route_card(FORECAST_METHOD, t, window, risk_cfg["green_below"], risk_cfg["red_above"],
                            data_age_min=0.0, max_data_age_min=risk_cfg["max_data_age_min"])
    members = states.shape[1]
    storm_cells = int(storms.storm_mask(frame, threshold_dbz)[near].sum()) if usable else None
    card.update({
        "label": FORECAST_LABEL.format(members=members),
        "note": (f"Risk is the share of the {members} members in which the flight comes within {buffer_km} "
                 f"km of a storm cell ({threshold_dbz} dBZ or more) while the aircraft is there. Storms are "
                 "added and none is taken away, so it leans high for the later departures."),
        "members": members,
        "storm_threshold_dbz": threshold_dbz,
        "buffer_km": buffer_km,
        "route_km": round(float(corridor.dist_km[-1]), 1),
        "flight_min": round(float(corridor.flight_min[-1]), 1),
        "storm_cells_near_route": storm_cells,
        "births_near_route": nowcast.births_near_route(p_birth, leads_min, route_km, buffer_km),
    })
    return card


def write_birth_pngs(out_dir: Path, t: datetime, p_birth: np.ndarray, leads_min: list[int],
                     rows: np.ndarray) -> dict:
    """Write birth_<HHMM>_<L>.png for each lead and return {lead in minutes as text: file name}.

    p_birth: (L, by, bx). rows: overlay.mercator_rows for the grid of cells.
    """
    one_block = np.ones((grid.CELLS_PER_BLOCK, grid.CELLS_PER_BLOCK), dtype=np.float32)
    names = {}
    for lead_min, p in zip(leads_min, p_birth):
        names[str(lead_min)] = f"birth_{t:%H%M}_{lead_min}.png"
        cells = np.kron(p, one_block)               # every cell of a block gets the block's probability
        mpl_image.imsave(out_dir / names[str(lead_min)], overlay.birth_rgba(cells[rows]),
                         pil_kwargs={"optimize": True})
    return names


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build web/replay/<day>/ from data/frames/<day>.npz")
    parser.add_argument("day", help="storm day, YYYYMMDD (UTC start date)")
    parser.add_argument("--allow-test-day", action="store_true",
                        help="build a day from the test or replay list (only once test days may be looked at)")
    args = parser.parse_args(argv)
    t_start = time.time()
    day = args.day
    datetime.strptime(day, "%Y%m%d")    # raises ValueError on a day that is not YYYYMMDD

    split = split_of(day)
    if split in HELD_OUT and not args.allow_test_day:
        raise SystemExit(f"{day} is a {split} day. Test days are not looked at before the final run; "
                         "pass --allow-test-day when that time has come.")

    box = settings()["grid"]
    route_cfg = settings()["route"]
    dbz, times = archive.load_day(data_dir() / "frames" / f"{day}.npz")
    _, ny, nx = dbz.shape

    # The bounds written to index.json come from settings.yaml, the arrays from the archive.
    # If the box has changed since the day was fetched, the image would be placed wrongly.
    ny_box = round((box["lat_max"] - box["lat_min"]) / grid.CELL_DEG)
    nx_box = round((box["lon_max"] - box["lon_min"]) / grid.CELL_DEG)
    if (ny, nx) != (ny_box, nx_box):
        raise ValueError(f"{day}: frames are {ny} x {nx} cells, but the box in settings.yaml is "
                         f"{ny_box} x {nx_box}")
    if split in HELD_OUT:
        # Past every refusal: this run does build files from a held-out day.
        log_test_opening(data_dir() / "test_opened.json", "scripts/build_replay.py",
                         sys.argv[1:] if argv is None else argv, OPENING_REASON, git_commit(REPO_ROOT))

    out_dir = REPLAY_DIR / day
    out_dir.mkdir(parents=True, exist_ok=True)
    # index.json is written anew without "briefings" (see the module docstring): remember to say so.
    index_path = out_dir / "index.json"
    had_briefings = index_path.exists() and bool(json.loads(index_path.read_text()).get("briefings"))
    rows = overlay.mercator_rows(box["lat_min"], box["lat_max"], ny)    # same for every frame

    corridor = route.sample_route(route_cfg["suntrax_lonlat"], route_cfg["mco_lonlat"],
                                  route_cfg["cruise_speed_kmh"])
    cells = route.route_cells(corridor, box["lat_max"], box["lon_min"], (ny, nx))
    threshold_dbz = settings()["storms"]["threshold_dbz"]
    risk_cfg, departures_min = settings()["risk"], route_cfg["departures_min"]

    # The forecast, if there is a birth model.
    model = load_birth_model()
    if model is not None:
        booster, calibrator = model
        k = grid.CELLS_PER_BLOCK
        static, row_lats, block_lons = grid_inputs(settings())
        feature_cfg = {**settings()["features"], "threshold_dbz": threshold_dbz}
        leads_min = list(settings()["forecast"]["lead_times_min"])
        cadence_min = settings()["archive"]["cadence_min"]
        if leads_min != [cadence_min * (i + 1) for i in range(len(leads_min))]:
            # ensemble_states takes frame i for lead number i: one lead per frame, none left out
            raise ValueError(f"forecast.lead_times_min {leads_min} must be every {cadence_min} min from "
                             f"{cadence_min} on")
        n_members = settings()["forecast"]["ensemble_members"]
        region = labels.evaluation_region(ny // k, nx // k, settings()["labels"]["edge_margin_km"], k)
        route_km = route.block_distance_km(cells, (ny, nx), k)
        known = labels.frames_known(dbz)

    frames = []
    n_forecasts = 0
    for slot, (frame, t) in enumerate(zip(dbz, times)):
        # Every slot gets a route card, also one with no frame: there the card says "unavailable".
        route_name = f"route_{t:%H%M}.json"
        births = None
        if model is not None and slot >= HISTORY_FRAMES and known[slot - HISTORY_FRAMES:slot + 1].all():
            p_birth = nowcast.birth_probabilities(dbz, times, slot, static, row_lats, block_lons, feature_cfg,
                                                  booster, calibrator, leads_min, region)
            advected = advection.advected_storm_masks(dbz[slot - HISTORY_FRAMES:slot + 1], len(leads_min),
                                                      threshold_dbz=threshold_dbz)
            states = nowcast.ensemble_states(storms.storm_mask(frame, threshold_dbz), advected, p_birth,
                                             n_members, nowcast.rng_for(day, slot), k)
            card = forecast_route_card(states, frame, t, leads_min, p_birth, corridor, cells, route_km,
                                       threshold_dbz, risk_cfg, departures_min)
            births = write_birth_pngs(out_dir, t, p_birth, leads_min, rows)
            n_forecasts += 1
        else:
            card = persistence_route_card(frame, t, corridor, cells, threshold_dbz, risk_cfg, departures_min)
        write_json(out_dir / route_name, card)
        entry = {"time_utc": iso_utc(t), "obs": None, "route": route_name}
        if model is not None:
            entry["births"] = births    # None for a slot with a persistence card
        frames.append(entry)
        if np.isnan(frame).all():       # the archive keeps a slot with no frame as all NaN
            continue
        entry["obs"] = f"obs_{t:%H%M}.png"
        mpl_image.imsave(out_dir / entry["obs"], overlay.reflectivity_rgba(frame[rows]),
                         pil_kwargs={"optimize": True})

    names = [f["obs"] for f in frames if f["obs"]]
    route_names = [f["route"] for f in frames]
    if len(set(names)) != len(names) or len(set(route_names)) != len(route_names):
        raise ValueError(f"{day}: two frames share one HHMM, so one file overwrote another")

    forecast_index = {}
    if model is not None:
        forecast_index["birth_legend"] = [{"percent": round(float(level) * 100, 3), "rgb": hex_colour(rgb)}
                                          for level, rgb in zip(overlay.BIRTH_LEVELS, overlay.BIRTH_RGB)]
        summary = model_summary()
        if summary is not None:
            forecast_index["model"] = summary

    write_json(out_dir / "index.json", {
        "mode": "replay",
        "day": day,
        "split": split,
        "source": f"NOAA MRMS {mrms.REFLECTIVITY}, s3://{mrms.BUCKET}",
        "built_utc": iso_utc(datetime.now(timezone.utc)),
        "bounds": {k: box[k] for k in ("lat_min", "lat_max", "lon_min", "lon_max")},
        "legend": [{"dbz": int(level), "rgb": hex_colour(rgb)}
                   for level, rgb in zip(overlay.DBZ_LEVELS, overlay.LEVEL_RGB)],
        "route": {"suntrax_lonlat": route_cfg["suntrax_lonlat"], "mco_lonlat": route_cfg["mco_lonlat"]},
        **forecast_index,
        "frames": frames,
    })
    write_json(out_dir / "briefing.json", {"placeholder": True, "text": PLACEHOLDER_BRIEFING})
    write_json(REPLAY_DIR / "days.json",
               {"days": sorted(p.parent.name for p in REPLAY_DIR.glob("*/index.json"))})

    size_mb = sum(p.stat().st_size for p in out_dir.iterdir()) / 1e6
    forecast_text = (f"{n_forecasts} with {FORECAST_METHOD} and birth PNGs, the rest" if model is not None
                     else "no birth model in artifacts/birth/, so all")
    print(f"{day} ({split or 'not in days.yaml'}): {len(names)} PNGs, {len(frames) - len(names)} slots "
          f"without a frame, {rows.size} x {nx} px each, {len(route_names)} route cards "
          f"({forecast_text} {BASELINE_LABEL}), {size_mb:.1f} MB in {out_dir}, "
          f"{time.time() - t_start:.0f} s")
    if had_briefings:
        print(f"index.json no longer lists briefings: run scripts/build_briefings.py {day}"
              + (" --allow-test-day" if split in HELD_OUT else ""))


if __name__ == "__main__":
    main()
