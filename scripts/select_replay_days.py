"""Choose the three replay days from the test days, by observed storm activity near the route.

    python scripts/select_replay_days.py            # print the ranking and the three days
    python scripts/select_replay_days.py --write    # and put them into config/days.yaml, replay:

Observed radar only: no labels, no model, no tables. So the choice cannot depend on how well any
forecast does, and it must be made (and committed) before scripts/evaluate.py scores anything.

The rule
    For every test day of config/days.yaml, count the storm cells (storms.storm_mask at
    storms.threshold_dbz) within 50 km of the SunTrax -> MCO route (route.* in settings.yaml), in
    every frame whose own UTC time is from 16:00 up to, not including, 24:00, and add the counts
    up. That sum is the day's activity: cell-frames, a number to rank days by, not an area.
    Days are ranked by it. The three replay days are
        busiest     the largest sum
        median      the median of the days whose sum is above 0 (the lower one if their number is even)
        quietest    the smallest sum among the days with radar coverage in at least 90% of those frames
    A frame has coverage when no cell within the 50 km is NaN (no coverage is not clear air; a
    slot with no frame is stored as all NaN). Without that condition a day with missing radar
    would pass for the quietest. Ties go to the earlier day.

--write replaces the line "replay: []" of config/days.yaml by the three days, under a comment
that states the rule, today's date (UTC) and that they were chosen before any test score. It is
refused if replay is not empty, if a test day has no frames file (the rule is over all test
days), or if the rule does not give three different days. Commit days.yaml afterwards:
scripts/evaluate.py refuses to run until it is.

A run that writes the days adds a record to data/test_opened.json (jobs.log_test_opening): the
test days' radar was looked at to make a choice. A run without --write records nothing.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

from stormlattice import archive, grid, route, storms
from stormlattice.config import data_dir, settings
from stormlattice.jobs import git_commit, log_test_opening

REPO_ROOT = Path(__file__).resolve().parents[1]
DAYS_FILE = REPO_ROOT / "config" / "days.yaml"

WINDOW_UTC_H = (16, 24)     # frames from 16:00 up to, not including, 24:00 UTC: the Florida afternoon
FOOTPRINT_KM = 50.0         # storm cells within this distance of the route are counted
MIN_COVERAGE = 0.9          # the quietest day needs radar coverage in this share of the frames
OPENING_REASON = "replay-day selection from observed radar; no labels or scores"


def corridor_activity(dbz, times, near, threshold_dbz):
    """One day's storm activity near the route: (storm cells, frames, frames with coverage).

    dbz: (T, ny, nx), times: its T UTC frame times, near: (ny, nx) bool, the cells that count.
    storm cells: the cells of `near` at or above threshold_dbz, added up over the frames whose
    time is in WINDOW_UTC_H. frames: how many frames that is. frames with coverage: those of
    them with no NaN in `near`.
    """
    # A storm day runs 10:00 to 10:00 UTC, so each hour of the day occurs once in it.
    in_window = np.array([WINDOW_UTC_H[0] <= t.hour < WINDOW_UTC_H[1] for t in times])
    values = dbz[in_window][:, near]                        # (frames, cells near the route)
    storm_cells = int(storms.storm_mask(values, threshold_dbz).sum())
    return storm_cells, int(in_window.sum()), int((~np.isnan(values).any(axis=1)).sum())


def rank(activity):
    """The days of `activity` ({day: (storm cells, frames, frames with coverage)}), busiest first.

    Days with the same number of storm cells are in date order.
    """
    return sorted(activity, key=lambda day: (-activity[day][0], day))


def choose(activity, min_coverage):
    """The replay days by the rule in the module docstring: {"busiest", "median", "quietest"}.

    activity: {day: (storm cells, frames, frames with coverage)}. An entry is None if no day
    qualifies: no day at all, no day with a storm cell, or none with enough coverage.
    """
    ranking = rank(activity)
    with_storms = [day for day in ranking if activity[day][0] > 0]          # busiest first
    covered = [day for day in ranking
               if activity[day][1] and activity[day][2] / activity[day][1] >= min_coverage]
    return {
        "busiest": ranking[0] if ranking else None,
        # busiest first, so the middle one, or the quieter of the two in the middle
        "median": with_storms[len(with_storms) // 2] if with_storms else None,
        # not covered[-1]: among days with the same sum that is the latest, and ties go to the earliest
        "quietest": min(covered, key=lambda day: (activity[day][0], day)) if covered else None,
    }


def replay_text(chosen, activity, threshold_dbz, today):
    """The lines that replace "replay: []" in days.yaml: the comment and the three days.

    chosen: what choose returned, with no None. today: the UTC date as text, YYYY-MM-DD.
    """
    def cells(role):
        return f"{chosen[role]}, {activity[chosen[role]][0]} storm cells"

    lines = [
        f"# Replay days: chosen before any test score, on {today} (UTC), by scripts/select_replay_days.py",
        "# from observed radar alone.",
        (f"# Rule: per test day, the storm cells ({threshold_dbz:g} dBZ or more) within {FOOTPRINT_KM:g} km "
         "of the SunTrax-MCO route,"),
        (f"# added up over the frames from {WINDOW_UTC_H[0]}:00 up to {WINDOW_UTC_H[1]}:00 UTC. "
         "The three days, in this order:"),
        f"#   the busiest day ({cells('busiest')})",
        f"#   the median of the days with a sum above 0, the lower one of two ({cells('median')})",
        (f"#   the quietest day with radar coverage in at least {MIN_COVERAGE:.0%} of those frames "
         f"({cells('quietest')})"),
        "replay:",
        *(f'  - "{chosen[role]}"' for role in ("busiest", "median", "quietest")),
    ]
    return "\n".join(lines) + "\n"


def write_replay(days_file, text):
    """Replace the line "replay: []" of days_file by `text`; every other line stays as it is.

    Raises ValueError, and writes nothing, if the file does not have exactly one such line or if
    the new file would not read back as the old lists plus the new replay days.
    """
    old_text = days_file.read_text()
    lines = old_text.splitlines(keepends=True)
    at = [i for i, line in enumerate(lines) if line.strip() == "replay: []"]
    if len(at) != 1:
        raise ValueError(f'{days_file}: expected one line "replay: []", found {len(at)}')
    new_text = "".join(lines[:at[0]]) + text + "".join(lines[at[0] + 1:])
    old, new = yaml.safe_load(old_text), yaml.safe_load(new_text)
    if {**new, "replay": []} != old or len(new["replay"]) != 3:
        raise ValueError(f"{days_file}: the new file would not hold the old lists and three replay days")
    part = days_file.with_name(days_file.name + ".part")
    part.write_text(new_text)
    part.replace(days_file)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Choose the replay days from the test days")
    parser.add_argument("--write", action="store_true",
                        help="put the three days into config/days.yaml (refused if replay is not empty)")
    args = parser.parse_args(argv)

    days = yaml.safe_load(DAYS_FILE.read_text())
    if args.write and days["replay"]:
        raise SystemExit(f"--write refused: replay in {DAYS_FILE} is not empty "
                         f"({', '.join(days['replay'])}). Replay days are chosen once.")

    cfg = settings()
    box, rt = cfg["grid"], cfg["route"]
    threshold_dbz = cfg["storms"]["threshold_dbz"]
    shape = (round((box["lat_max"] - box["lat_min"]) / grid.CELL_DEG),
             round((box["lon_max"] - box["lon_min"]) / grid.CELL_DEG))
    corridor = route.sample_route(rt["suntrax_lonlat"], rt["mco_lonlat"], rt["cruise_speed_kmh"])
    cells = route.route_cells(corridor, box["lat_max"], box["lon_min"], shape)
    near = route.footprint(cells, FOOTPRINT_KM, shape)

    frames_dir = data_dir() / "frames"
    activity, missing = {}, []
    for day in days["test"]:
        path = frames_dir / f"{day}.npz"
        if not path.exists():
            missing.append(day)
            continue
        dbz, times = archive.load_day(path)
        if dbz.shape[1:] != shape:
            # e.g. a frames file fetched before the box in settings.yaml changed: the route
            # would be laid over the wrong cells
            raise ValueError(f"{path}: frames are {dbz.shape[1]} x {dbz.shape[2]} cells, but the box in "
                             f"settings.yaml is {shape[0]} x {shape[1]}")
        activity[day] = corridor_activity(dbz, times, near, threshold_dbz)

    chosen = choose(activity, MIN_COVERAGE)
    role_of = {day: role for role, day in chosen.items() if day is not None}
    print(f"Observed storm activity near the route on the {len(activity)} test days with a frames file "
          f"(of {len(days['test'])}).")
    print(f"storm cells: cells at {threshold_dbz:g} dBZ or more within {FOOTPRINT_KM:g} km of the "
          f"SunTrax-MCO route ({int(near.sum())} cells), added up over the frames from "
          f"{WINDOW_UTC_H[0]}:00 up to {WINDOW_UTC_H[1]}:00 UTC.")
    print("coverage: the share of those frames with radar data in every one of those cells.")
    print(f"{'rank':>4s} {'day':9s} {'storm cells':>12s} {'frames':>7s} {'coverage':>9s}")
    for n, day in enumerate(rank(activity), start=1):
        storm_cells, frames, covered = activity[day]
        coverage = f"{covered / frames:9.0%}" if frames else f"{'-':>9s}"
        print(f"{n:4d} {day:9s} {storm_cells:12d} {frames:7d} {coverage}   {role_of.get(day, '')}")
    if missing:
        print(f"No frames file: {len(missing)} test days ({', '.join(missing)})")
    print()
    for role, day in chosen.items():
        print(f"{role:9s} {day or 'no day qualifies'}")

    if not args.write:
        return
    if missing:
        raise SystemExit("--write refused: the rule is over all test days, and some have no frames file.")
    if None in chosen.values() or len(set(chosen.values())) != 3:
        raise SystemExit("--write refused: the rule does not give three different days.")
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    commit = git_commit(REPO_ROOT)      # before days.yaml changes, so the write itself is not "-dirty"
    write_replay(DAYS_FILE, replay_text(chosen, activity, threshold_dbz, today))
    log_test_opening(data_dir() / "test_opened.json", "scripts/select_replay_days.py",
                     sys.argv[1:] if argv is None else argv, OPENING_REASON, commit)
    print(f"Wrote the three days to {DAYS_FILE}. Commit it before scripts/evaluate.py is run.")


if __name__ == "__main__":
    main()
