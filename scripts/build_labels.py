"""Build the birth label tables: one file per storm day of the train, validation or test split.

    python scripts/build_labels.py --split train
    python scripts/build_labels.py --split validation --days 20250601 20250603 --workers 1
    python scripts/build_labels.py --split train --overwrite       # after the label rules changed
    python scripts/build_labels.py --split test --final --reason "final evaluation"

Reads data/frames/<YYYYMMDD>.npz (archive.load_day), labels every issue time and lead with
labels.label_day, with advection.advected_storm_masks as its advection, and writes:

    data/labels/<split>/<YYYYMMDD>.npz      one row per issue time and lead
        t0_slot    (n,) int16               the issue frame: its slot index in the storm day
        t0_unix    (n,) int64               that frame's own time, seconds since 1970 UTC
        lead_min   (n,) int16               the lead time in minutes
        labels     (n, by, bx) int8         1 = birth, 0 = no birth, -1 = unknown (not scored)

    data/labels/<split>/manifest.json
        rules           the label rules the files were built with (label_settings below)
        git_commit      the commit of the last run that built a day, with "-dirty" if tracked
                        files had uncommitted changes ("unknown" if git fails)
        generated_utc   when that run last wrote this file
        days            per storm day: issue times, births, no-births (in total and per lead, in
                        the order of rules.leads), the unknown fraction, seconds, and the commit

A label is unknown when its block is outside the evaluation region or a frame it needs is
missing. So the unknown fraction is never 0: the margin alone is about a third of the blocks.
An issue time whose motion history has a missing frame gets no rows at all.

Resumable: a day is already built when its label file exists AND the manifest lists the day; it
is skipped unless --overwrite is given. A label file the manifest does not list (built under
other rules, or left by a crash in the middle of a rebuild) is built again. Files and the
manifest are written as .part and renamed when complete, and the manifest is saved after every
day, so after a crash or Ctrl+C just run it again. Days with no frames file are counted and skipped.

All files of a split are built with the same rules. If the rules in settings.yaml no longer match
the manifest, the script stops; --overwrite (without --days) then rebuilds the whole split.

Days run in parallel, one process per day. --workers 1 runs in this process and stops at the first
error with its traceback, which is easier to debug. With more workers a failed day is reported
and the others go on.

Test days are refused unless --final is given: they are opened only at the final evaluation.
--final needs --reason, and every such run adds a record to data/test_opened.json
(jobs.log_test_opening): when, which commit, which command and why.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

import cv2
import numpy as np
import yaml

from stormlattice import advection, archive, grid, labels
from stormlattice.config import data_dir, settings
from stormlattice.jobs import git_commit, log_test_opening, write_json

REPO_ROOT = Path(__file__).resolve().parents[1]
DAYS_FILE = REPO_ROOT / "config" / "days.yaml"


def whole_frames(minutes, cadence_min, name):
    """`minutes` as a number of frames. ValueError naming the setting if it is not a whole number."""
    frames, rest = divmod(minutes, cadence_min)
    if rest:
        raise ValueError(f"{name}: {minutes} min is not a whole number of {cadence_min}-minute frames")
    return int(frames)


def label_settings(settings):
    """The label rules from settings.yaml, as one JSON-safe dict: build_day's `rules`.

    leads and quiet_frames are in frames. region_shape is (blocks north-south, blocks east-west)
    of the box in settings.yaml; with margin_km it stands for the evaluation region.
    ValueError if a time in minutes is not a whole number of frames, or if labels.window_min and
    labels.persist_frames describe different windows.
    """
    lab, box = settings["labels"], settings["grid"]
    cadence_min = settings["archive"]["cadence_min"]
    # The window [t0+L, t0+L+window_min] is given twice: in minutes and as a number of frames.
    # Only persist_frames reaches label_day, so the two must agree.
    span_min = (lab["persist_frames"] - 1) * cadence_min
    if lab["window_min"] != span_min:
        raise ValueError(f"labels.window_min = {lab['window_min']} min, but labels.persist_frames = "
                         f"{lab['persist_frames']} frames span {span_min} min")
    return {
        "threshold_dbz": settings["storms"]["threshold_dbz"],
        "min_cells": lab["min_cells"],
        "persist_frames": lab["persist_frames"],
        "quiet_frames": whole_frames(lab["quiet_before_min"], cadence_min, "labels.quiet_before_min"),
        "leads": [whole_frames(lead_min, cadence_min, "forecast.lead_times_min")
                  for lead_min in settings["forecast"]["lead_times_min"]],
        "tolerance_km": lab["advected_tolerance_km"],
        "k": grid.CELLS_PER_BLOCK,
        "margin_km": lab["edge_margin_km"],
        "region_shape": [round((box["lat_max"] - box["lat_min"]) / grid.BLOCK_DEG),
                         round((box["lon_max"] - box["lon_min"]) / grid.BLOCK_DEG)],
        "cadence_min": cadence_min,     # only to store the lead times in minutes
    }


def build_day(frames_path, out_path, rules):
    """Label one storm day and write out_path (see the module docstring). Returns the day's stats.

    rules: the dict from label_settings. Raises ValueError, and writes nothing, if the frames do
    not have the block shape in rules["region_shape"].
    Stats: issue_times, positives, negatives, positives_by_lead, negatives_by_lead (in the order
    of rules["leads"]), unknown_fraction (of all label values) and seconds.
    """
    t_start = time.perf_counter()
    dbz, times = archive.load_day(frames_path)
    k = rules["k"]
    n_by, n_bx = dbz.shape[1] // k, dbz.shape[2] // k
    if [n_by, n_bx] != list(rules["region_shape"]):
        # e.g. a frames file fetched before the box in settings.yaml changed
        raise ValueError(f"{frames_path}: {n_by} x {n_bx} blocks, but the rules expect "
                         f"{rules['region_shape'][0]} x {rules['region_shape'][1]}")
    region = labels.evaluation_region(n_by, n_bx, rules["margin_km"], k)
    advect = partial(advection.advected_storm_masks, threshold_dbz=rules["threshold_dbz"])
    t0s, leads, y = labels.label_day(
        dbz, advect, tuple(rules["leads"]), region, threshold_dbz=rules["threshold_dbz"],
        min_cells=rules["min_cells"], persist_frames=rules["persist_frames"],
        quiet_frames=rules["quiet_frames"], tolerance_km=rules["tolerance_km"], k=k)
    # With no usable issue time label_day returns empty float arrays; give them their real types.
    t0s, leads = t0s.astype(np.int64), leads.astype(np.int64)
    y = y.reshape(-1, n_by, n_bx)

    unknown = np.isnan(y)
    out = np.where(unknown, -1, y).astype(np.int8)
    times_unix = np.array([int(t.timestamp()) for t in times], dtype=np.int64)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    part = out_path.with_name(out_path.name + ".part")
    with open(part, "wb") as f:         # pass a file, so NumPy can't add ".npz" to the name
        np.savez_compressed(f, t0_slot=t0s.astype(np.int16), t0_unix=times_unix[t0s],
                            lead_min=(leads * rules["cadence_min"]).astype(np.int16), labels=out)
    part.replace(out_path)              # appears under its real name only when complete

    positives_by_lead = [int((out[leads == lead] == 1).sum()) for lead in rules["leads"]]
    negatives_by_lead = [int((out[leads == lead] == 0).sum()) for lead in rules["leads"]]
    return {
        "issue_times": len(np.unique(t0s)),
        "positives": sum(positives_by_lead),
        "negatives": sum(negatives_by_lead),
        "positives_by_lead": positives_by_lead,
        "negatives_by_lead": negatives_by_lead,
        "unknown_fraction": round(float(unknown.mean()), 4) if out.size else 1.0,  # no rows: nothing known
        "seconds": round(time.perf_counter() - t_start, 1),
    }


def one_opencv_thread():
    """Start-up of a worker process: OpenCV single-threaded, so N workers use N cores, not more."""
    cv2.setNumThreads(1)


def run_days(todo, rules, workers):
    """Build each (day, frames_path, out_path) of `todo`; yield (day, stats) as days finish.

    With more than one worker a failed day yields (day, the exception) and the rest go on.
    With one worker everything runs in this process and an error is raised as it happens.
    """
    if workers == 1:
        for day, frames_path, out_path in todo:
            yield day, build_day(frames_path, out_path, rules)
        return
    with ProcessPoolExecutor(max_workers=workers, initializer=one_opencv_thread) as pool:
        futures = {pool.submit(build_day, frames_path, out_path, rules): day
                   for day, frames_path, out_path in todo}
        for future in as_completed(futures):
            # Catch everything on purpose: one bad day must not stop an overnight batch.
            try:
                yield futures[future], future.result()
            except Exception as e:      # noqa: BLE001
                yield futures[future], e


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build birth label tables for the days of one split")
    parser.add_argument("--split", required=True, choices=("train", "validation", "test"),
                        help="which list of config/days.yaml (test only with --final)")
    parser.add_argument("--days", nargs="+", metavar="YYYYMMDD", help="only these days of the split")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 1) - 2),
                        help="processes, one day each (default: cores - 2); 1 runs in this process")
    parser.add_argument("--overwrite", action="store_true", help="rebuild days whose label file exists")
    parser.add_argument("--final", action="store_true",
                        help="open the test days: only with --split test, and only for the final evaluation")
    parser.add_argument("--reason", help="why the test days are opened (required with --final)")
    args = parser.parse_args(argv)
    if args.split == "test" and not args.final:
        raise SystemExit("--split test refused: test days are opened only at the final evaluation")
    if args.final and args.split != "test":
        raise SystemExit("--final is only for --split test")
    if args.final and not args.reason:
        raise SystemExit("--final needs --reason: why the test days are opened")

    days = yaml.safe_load(DAYS_FILE.read_text())[args.split]
    if args.days:
        other = [d for d in args.days if d not in days]
        if other:
            raise SystemExit(f"{', '.join(other)}: not in the {args.split} list of config/days.yaml")
        days = [d for d in days if d in args.days]

    rules = label_settings(settings())
    commit = git_commit(REPO_ROOT)
    frames_dir = data_dir() / "frames"
    out_dir = data_dir() / "labels" / args.split
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.json"
    manifest = {"rules": rules, "git_commit": commit, "generated_utc": None, "days": {}}
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text())
        if old["rules"] == rules:
            manifest = old              # same rules: keep the stats of the days already built
        elif not args.overwrite:
            raise SystemExit(f"{manifest_path} was built with different rules than settings.yaml gives "
                             f"now.\n  manifest: {old['rules']}\n  now:      {rules}\n"
                             "Rebuild the whole split with --overwrite (without --days).")
        elif args.days:
            # Rebuilding some days would leave one split labelled under two sets of rules.
            raise SystemExit("The rules changed, so every day of the split must be rebuilt: "
                             "run --overwrite without --days.")

    if args.final:
        # Recorded once nothing can refuse the run any more, and before a test day is read.
        log_test_opening(data_dir() / "test_opened.json", "scripts/build_labels.py",
                         sys.argv[1:] if argv is None else argv, args.reason, commit)

    todo, missing, n_on_disk = [], [], 0
    for day in days:
        frames_path, out_path = frames_dir / f"{day}.npz", out_dir / f"{day}.npz"
        if not frames_path.exists():
            missing.append(day)
        elif out_path.exists() and day in manifest["days"] and not args.overwrite:
            n_on_disk += 1
            print(f"{day} already on disk, skipped", flush=True)
        else:
            if out_path.exists() and not args.overwrite:
                # built under other rules, or a crash between writing the file and the manifest
                print(f"{day} label file not in manifest, rebuilding", flush=True)
            todo.append((day, frames_path, out_path))
    if missing:
        print(f"No frames file: {len(missing)} days (first: {', '.join(missing[:3])})", flush=True)

    failed = []
    t_start = time.time()
    workers = max(1, min(args.workers, len(todo)))
    for n, (day, result) in enumerate(run_days(todo, rules, workers), start=1):
        if isinstance(result, Exception):
            failed.append(day)
            print(f"[{n}/{len(todo)}] {day} FAILED: {result!r}", flush=True)
            continue
        manifest["days"][day] = {**result, "git_commit": commit}
        manifest["days"] = dict(sorted(manifest["days"].items()))
        manifest["git_commit"] = commit
        manifest["generated_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        write_json(manifest_path, manifest)     # after every day, so a crash loses no stats
        print(f"[{n}/{len(todo)}] {day}  {result['issue_times']} issue times  "
              f"{result['positives']} births  {result['negatives']} no birth  "
              f"{result['unknown_fraction']:.1%} unknown  {result['seconds']:.0f} s", flush=True)

    print()
    print(f"Birth rate per lead, births / (births + no birth), over the {len(manifest['days'])} "
          f"{args.split} days in the manifest:")
    for i, lead in enumerate(rules["leads"]):
        positives = sum(d["positives_by_lead"][i] for d in manifest["days"].values())
        scored = positives + sum(d["negatives_by_lead"][i] for d in manifest["days"].values())
        rate = f"{positives / scored:.4%}" if scored else "-"
        print(f"  +{lead * rules['cadence_min']:3d} min  {positives:10d} / {scored:12d}  {rate:>9s}")
    print(f"Built {len(todo) - len(failed)} days in {(time.time() - t_start) / 60:.1f} min with "
          f"{workers} worker(s). Already on disk: {n_on_disk}. No frames file: {len(missing)}. "
          f"Failed: {failed or 'none'}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
