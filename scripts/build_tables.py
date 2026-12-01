"""Build the feature tables for the birth model: one file per storm day of the train, validation or
test split.

    python scripts/build_tables.py --split train
    python scripts/build_tables.py --split validation --days 20250601 20250603 --workers 1
    python scripts/build_tables.py --split train --overwrite       # after the rules or the labels changed
    python scripts/build_tables.py --split test --final --reason "final evaluation"

One row is one block at one issue time and one lead whose birth label is known (0 or 1). For each
storm day listed in data/labels/<split>/manifest.json the script reads

    data/frames/<YYYYMMDD>.npz              the radar frames (archive.load_day)
    data/labels/<split>/<YYYYMMDD>.npz      the birth labels (scripts/build_labels.py)
    artifacts/geography.npz                 the static features (scripts/build_geography.py)

and writes

    data/tables/<split>/<YYYYMMDD>.npz
        X               (n, F) float32      the features (features.feature_stack), columns in the
                                            order of feature_names
        y               (n,) int8           1 = birth, 0 = no birth
        w               (n,) float32        the row's weight (see "Thinning")
        t0_slot         (n,) int16          the issue frame: its slot index in the storm day
        lead_min        (n,) int16          the lead time in minutes
        block_row, block_col   (n,) int16   which block
        feature_names   (F,) str            features.FEATURE_NAMES

    data/tables/<split>/manifest.json
        rules           what the tables were built with: the feature names, the features settings,
                        the negative fraction, and the rules of the labels manifest
        git_commit      the commit of the last run that built a day (stormlattice/jobs.py)
        generated_utc   when that run last wrote this file
        days            per storm day: rows, positives, negatives kept, negatives seen, seconds,
                        the commit that built the table, and labels_git_commit, the commit that
                        built the day's labels, so a table names the labels it came from

Thinning
    Births are rare. A train table keeps every birth, and each no-birth row with probability
    tables.train_negative_fraction; a kept no-birth row gets the weight 1 / fraction and a birth
    the weight 1, so weighted counts estimate the complete table. Validation and test tables keep
    every row, all with weight 1: the model is calibrated and scored on complete days.
    The draw is seeded with the day (20220601 for storm day "20220601"), so a rebuild keeps the same rows.

Days come from the labels manifest, not from the files in the labels folder. A day of the split
that the labels manifest does not list, or that has no frames file, is counted and skipped.
The script stops if the labels were built for other lead times than forecast.lead_times_min, or
with another storm threshold than storms.threshold_dbz.

Resumable, like build_labels: a day is already built when its table file exists, the manifest
lists it, AND its labels_git_commit is still that day's commit in the labels manifest; it is
skipped unless --overwrite is given. A day whose labels were rebuilt since is built again.
Files and the manifest are written as .part and renamed when complete, and the manifest is saved
after every day. If the rules no longer match the manifest (settings changed, or the labels were
rebuilt under other rules), the script stops; --overwrite (without --days) then rebuilds the
whole split.

Days run in parallel, one process per day. --workers 1 runs in this process and stops at the first
error with its traceback. With more workers a failed day is reported and the others go on.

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
from pathlib import Path

import numpy as np
import yaml

from stormlattice import archive, features, geography, grid
from stormlattice.config import data_dir, settings
from stormlattice.jobs import git_commit, log_test_opening, write_json

REPO_ROOT = Path(__file__).resolve().parents[1]
DAYS_FILE = REPO_ROOT / "config" / "days.yaml"
GEOGRAPHY_PATH = REPO_ROOT / "artifacts" / "geography.npz"


def feature_settings(settings):
    """features.feature_stack's cfg: the `features` section of settings.yaml plus the storm threshold."""
    return {**settings["features"], "threshold_dbz": settings["storms"]["threshold_dbz"]}


def grid_inputs(settings):
    """What feature_stack needs to know about the box in settings.yaml.

    Returns (static, row_lats, block_lons): the static features per block from artifacts/geography.npz,
    the latitude of each row of cells, and the longitude of each block centre.
    """
    box = settings["grid"]
    row_lats, lons = geography.cell_centres(box["lat_min"], box["lat_max"], box["lon_min"], box["lon_max"])
    static = features.static_blocks(geography.load(GEOGRAPHY_PATH), grid.CELLS_PER_BLOCK)
    return static, row_lats, features.block_centre_lons(lons, grid.CELLS_PER_BLOCK)


def build_table_day(frames_path, labels_path, out_path, static, row_lats, block_lons, cfg,
                    negative_fraction, seed):
    """Build the feature table of one storm day and write out_path (see the module docstring).

    static, row_lats, block_lons, cfg: as for features.feature_stack. negative_fraction: the share
    of no-birth rows to keep, 0 < fraction <= 1; 1 keeps every row. seed: for the draw of which
    no-birth rows to keep. Returns the day's stats: rows, positives, negatives_kept,
    negatives_seen (no-birth rows before thinning) and seconds.
    """
    if not 0 < negative_fraction <= 1:
        raise ValueError(f"negative_fraction must be above 0 and at most 1, got {negative_fraction}")
    t_start = time.perf_counter()
    dbz, times = archive.load_day(frames_path)
    with np.load(labels_path) as f:
        t0_slot, lead_min, y = f["t0_slot"], f["lead_min"], f["labels"]     # y: (rows, by, bx)
    if y.shape[1:] != static["land_frac"].shape:
        raise ValueError(f"{labels_path}: labels are {y.shape[1]} x {y.shape[2]} blocks, the static "
                         f"features {static['land_frac'].shape[0]} x {static['land_frac'].shape[1]}")

    keep = y >= 0                                           # known labels only: -1 is not scored
    negatives_seen = int((y == 0).sum())
    if negative_fraction < 1:
        # One draw for every label value of the day, used or not: which rows are kept then depends
        # only on the seed and the shape of the label file.
        draw = np.random.default_rng(seed).random(y.shape)
        keep &= (y == 1) | (draw < negative_fraction)
    row, block_row, block_col = np.nonzero(keep)            # sorted by row of the label file
    y_kept = y[keep]

    x = np.empty((len(row), len(features.FEATURE_NAMES)), dtype=np.float32)
    for t0 in np.unique(t0_slot):
        rows = np.flatnonzero(t0_slot == t0)                # this issue time's label rows: one per lead
        stack = features.feature_stack(dbz, times, int(t0), lead_min[rows], static, row_lats, block_lons, cfg)
        for i, label_row in enumerate(rows):
            start, stop = np.searchsorted(row, [label_row, label_row + 1])
            x[start:stop] = stack[i][keep[label_row]]       # the kept blocks, in the order of `row`

    weight = np.where(y_kept == 1, 1.0, 1.0 / negative_fraction).astype(np.float32)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    part = out_path.with_name(out_path.name + ".part")
    with open(part, "wb") as f:         # pass a file, so NumPy can't add ".npz" to the name
        np.savez_compressed(f, X=x, y=y_kept, w=weight, t0_slot=t0_slot[row], lead_min=lead_min[row],
                            block_row=block_row.astype(np.int16), block_col=block_col.astype(np.int16),
                            feature_names=np.array(features.FEATURE_NAMES))
    part.replace(out_path)              # appears under its real name only when complete

    positives = int((y_kept == 1).sum())
    return {
        "rows": len(row),
        "positives": positives,
        "negatives_kept": len(row) - positives,
        "negatives_seen": negatives_seen,
        "seconds": round(time.perf_counter() - t_start, 1),
    }


def run_days(todo, workers):
    """Run build_table_day(*args) for each (day, args) of `todo`; yield (day, stats) as days finish.

    With more than one worker a failed day yields (day, the exception) and the rest go on.
    With one worker everything runs in this process and an error is raised as it happens.
    """
    if workers == 1:
        for day, args in todo:
            yield day, build_table_day(*args)
        return
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(build_table_day, *args): day for day, args in todo}
        for future in as_completed(futures):
            # Catch everything on purpose: one bad day must not stop an overnight batch.
            try:
                yield futures[future], future.result()
            except Exception as e:      # noqa: BLE001
                yield futures[future], e


def labels_commit(labels_manifest, day):
    """The commit that built `day`'s labels: which label build a table came from."""
    return labels_manifest["days"][day].get("git_commit", "unknown")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build feature tables for the days of one split")
    parser.add_argument("--split", required=True, choices=("train", "validation", "test"),
                        help="which list of config/days.yaml (test only with --final)")
    parser.add_argument("--days", nargs="+", metavar="YYYYMMDD", help="only these days of the split")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 1) - 2),
                        help="processes, one day each (default: cores - 2); 1 runs in this process")
    parser.add_argument("--overwrite", action="store_true", help="rebuild days whose table file exists")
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

    cfg_all = settings()
    frames_dir = data_dir() / "frames"
    labels_dir = data_dir() / "labels" / args.split
    if not (labels_dir / "manifest.json").exists():
        raise SystemExit(f"{labels_dir / 'manifest.json'} not found: "
                         f"run scripts/build_labels.py --split {args.split} first")
    labels_manifest = json.loads((labels_dir / "manifest.json").read_text())
    label_rules = labels_manifest["rules"]
    label_leads_min = [lead * label_rules["cadence_min"] for lead in label_rules["leads"]]
    if label_leads_min != list(cfg_all["forecast"]["lead_times_min"]):
        raise SystemExit(f"The labels were built for the lead times {label_leads_min} min, but "
                         f"forecast.lead_times_min is {cfg_all['forecast']['lead_times_min']}. "
                         "Rebuild the labels first.")
    if cfg_all["storms"]["threshold_dbz"] != label_rules["threshold_dbz"]:
        raise SystemExit(f"storms.threshold_dbz is {cfg_all['storms']['threshold_dbz']} dBZ, but the "
                         f"labels were built with {label_rules['threshold_dbz']} dBZ: features and "
                         "labels would use different storm thresholds; rebuild the labels.")

    cfg = feature_settings(cfg_all)
    # Thinning is for training only: validation and test days stay complete, for calibration and scoring.
    negative_fraction = cfg_all["tables"]["train_negative_fraction"] if args.split == "train" else 1.0
    rules = {
        "feature_names": features.FEATURE_NAMES,
        "features": cfg,
        "negative_fraction": negative_fraction,
        "labels_rules": label_rules,
    }
    commit = git_commit(REPO_ROOT)
    out_dir = data_dir() / "tables" / args.split
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.json"
    manifest = {"rules": rules, "git_commit": commit, "generated_utc": None, "days": {}}
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text())
        if old["rules"] == rules:
            manifest = old              # same rules: keep the stats of the days already built
        elif not args.overwrite:
            # keys of either side: a manifest written by an older version may have other keys
            changed = sorted(key for key in set(old["rules"]) | set(rules)
                             if old["rules"].get(key) != rules.get(key))
            raise SystemExit(f"{manifest_path} was built with different rules than the settings and "
                             f"the labels manifest give now (changed: {', '.join(changed)}).\n"
                             "Rebuild the whole split with --overwrite (without --days).")
        elif args.days:
            # Rebuilding some days would leave one split built under two sets of rules.
            raise SystemExit("The rules changed, so every day of the split must be rebuilt: "
                             "run --overwrite without --days.")

    if args.final:
        # Recorded once nothing can refuse the run any more, and before a test day is read.
        log_test_opening(data_dir() / "test_opened.json", "scripts/build_tables.py",
                         sys.argv[1:] if argv is None else argv, args.reason, commit)

    todo, no_labels, no_frames, n_on_disk = [], [], [], 0
    for day in days:
        frames_path, labels_path, out_path = (folder / f"{day}.npz"
                                              for folder in (frames_dir, labels_dir, out_dir))
        if day not in labels_manifest["days"] or not labels_path.exists():
            no_labels.append(day)
        elif not frames_path.exists():
            no_frames.append(day)
        elif args.overwrite or not out_path.exists():
            todo.append((day, frames_path, labels_path, out_path))
        elif day not in manifest["days"]:
            # built under other rules, or a crash between writing the file and the manifest
            print(f"{day} table file not in manifest, rebuilding", flush=True)
            todo.append((day, frames_path, labels_path, out_path))
        elif manifest["days"][day].get("labels_git_commit") != labels_commit(labels_manifest, day):
            print(f"{day} labels rebuilt since this table, rebuilding", flush=True)
            todo.append((day, frames_path, labels_path, out_path))
        else:
            n_on_disk += 1
            print(f"{day} already on disk, skipped", flush=True)
    for reason, skipped in (("No labels", no_labels), ("No frames file", no_frames)):
        if skipped:
            print(f"{reason}: {len(skipped)} days (first: {', '.join(skipped[:3])})", flush=True)

    failed = []
    t_start = time.time()
    workers = max(1, min(args.workers, len(todo)))
    if todo:
        static, row_lats, block_lons = grid_inputs(cfg_all)
        # seed = the day as a number, so a rebuild of a day keeps the same no-birth rows
        todo = [(day, (frames_path, labels_path, out_path, static, row_lats, block_lons, cfg,
                       negative_fraction, int(day)))
                for day, frames_path, labels_path, out_path in todo]
    for n, (day, result) in enumerate(run_days(todo, workers), start=1):
        if isinstance(result, Exception):
            failed.append(day)
            print(f"[{n}/{len(todo)}] {day} FAILED: {result!r}", flush=True)
            continue
        manifest["days"][day] = {**result, "git_commit": commit,
                                 "labels_git_commit": labels_commit(labels_manifest, day)}
        manifest["days"] = dict(sorted(manifest["days"].items()))
        manifest["git_commit"] = commit
        manifest["generated_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        write_json(manifest_path, manifest)     # after every day, so a crash loses no stats
        print(f"[{n}/{len(todo)}] {day}  {result['rows']} rows  {result['positives']} births  "
              f"{result['negatives_kept']} of {result['negatives_seen']} no-birth rows kept  "
              f"{result['seconds']:.0f} s", flush=True)

    built = manifest["days"].values()
    rows, positives = sum(d["rows"] for d in built), sum(d["positives"] for d in built)
    # sum of w * y is the births; sum of w is the births plus the kept no-births at 1 / fraction each
    weight = positives + sum(d["negatives_kept"] for d in built) / negative_fraction
    rate = f"{positives / weight:.4%}" if weight else "-"
    print()
    print(f"The {len(built)} {args.split} days in the manifest: {rows} rows, {positives} births, "
          f"weighted birth rate {rate} (negative fraction {negative_fraction:g}).")
    print(f"Built {len(todo) - len(failed)} days in {(time.time() - t_start) / 60:.1f} min with "
          f"{workers} worker(s). Already on disk: {n_on_disk}. No labels: {len(no_labels)}. "
          f"No frames file: {len(no_frames)}. Failed: {failed or 'none'}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
