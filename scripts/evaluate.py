"""Score the birth model on the held-out test days: the final evaluation.

    python scripts/evaluate.py --reason "final evaluation for the submission"

Test days are scored once, at the end. Every run adds a record to data/test_opened.json
(jobs.log_test_opening), so a second run is on the record too.

What is scored
    One row is one 0.08 deg block (about 8 km) at one issue time and one lead; the outcome is a
    birth (1) or no birth (0) in that block. Four forecasts of the birth probability per row:
        zero          0 everywhere: advection alone, which moves the storms and has no births
        climatology   the birth rate of the block and UTC hour on the train days (the reference)
        raw           the birth model's own probability
        calibrated    the birth model after the calibrator fitted on the validation days
    Nothing was fitted on the test days, so every score here is out-of-sample.

    For each lead, for the core group (leads 30-60 min, the claim) and for all leads together:
        rows, base rate (the share of rows with a birth), the Brier score of each forecast
        BSS of calibrated against the climatology: THE HEADLINE. BSS = 1 - Brier / Brier of the
            reference; above 0 beats the reference
        its 95% bootstrap interval over test days (metrics.bootstrap_bss, 1000 resamples, seed 0)
        on how many test days calibrated has the lower Brier score than the climatology
        BSS of calibrated against zero, BSS of raw against the climatology
    The Brier score of the zero forecast equals the base rate: (0 - y)^2 = y.
    Reliability of the calibrated model on the test days: about 20 bins of equal row count (fewer
    when many rows share one probability), each with its mean predicted probability, the share
    of its rows that were births, and its row count.

What is NOT scored here (docs/design.md, Evaluation): persistence, deterministic and probabilistic
advection as forecasts of the storm mask, the deaths-only and climatological-births rows, the
lattice and route risk, CSI with frequency bias, the birth hit rate with false-alarm ratio.
Those need the storm-mask forecasts; this script scores the birth probabilities only.

Reads artifacts/birth/ (model.json, calibration.npz, climatology.npz, report.json from
scripts/train_birth.py) and data/tables/test/ (scripts/build_tables.py --split test --final),
one test day at a time, twice: a sampling pass (1% of the rows, for the edges of the reliability
bins) and the scoring pass. Writes

    artifacts/birth/test_report.json    every number, per-day Brier scores, the reliability bins
    docs/results.md                     the score table; the same text is printed

The script refuses to run unless
    replay in config/days.yaml is not empty and the file is committed (no difference to HEAD):
        the replay days must be on the record before any test score exists
    the four files of artifacts/birth/ exist
    the train tables on disk are the ones the model was trained on: the commit in their
        manifest equals the one report.json stored at training
    the test tables were built with the feature names, feature settings and label rules of the
        train tables, have the feature names the model was trained with, and are complete
    every test day of config/days.yaml has a table (--allow-missing-days scores the rest and
        says so in both outputs)
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import xgboost
import yaml

from stormlattice import birth_model, metrics
from stormlattice.birth_model import Calibrator, Climatology
from stormlattice.config import data_dir
from stormlattice.jobs import git_commit, log_test_opening, write_json

REPO_ROOT = Path(__file__).resolve().parents[1]
DAYS_FILE = REPO_ROOT / "config" / "days.yaml"
ARTIFACTS_DIR = REPO_ROOT / "artifacts" / "birth"
RESULTS_PATH = REPO_ROOT / "docs" / "results.md"
ARTIFACTS = ("model.json", "calibration.npz", "climatology.npz", "report.json")
COLUMNS = ("X", "y", "t0_slot", "lead_min", "block_row", "block_col")
FORECASTS = ("zero", "climatology", "raw", "calibrated")
CORE_LEADS_MIN = (30, 60)       # the claim is about leads from 30 to 60 minutes
N_RESAMPLES, BOOTSTRAP_SEED = 1000, 0
RELIABILITY_BINS = 20
EDGE_SAMPLE_FRACTION = 0.01     # share of test rows whose calibrated probability sets the bin edges


def is_committed(repo_dir, path):
    """True if `path` is the same in the work tree as in the last commit of the repo in repo_dir.

    False if it differs (staged or not), and also if git cannot say.
    """
    try:
        # check=False: the exit code is the answer (0 = no difference, 1 = differs, more = git failed)
        return subprocess.run(["git", "diff", "--quiet", "HEAD", "--", str(path)], cwd=repo_dir,
                              capture_output=True, check=False).returncode == 0
    except OSError:
        return False


def load_table(path):
    """One day's table (scripts/build_tables.py) as a dict of arrays."""
    with np.load(path) as f:
        return {name: f[name] for name in COLUMNS}


def groups(lead_min, leads_min):
    """(name, rows of the table in that group): "core", "all", then one per lead, named "10" .. "60"."""
    yield "core", (lead_min >= CORE_LEADS_MIN[0]) & (lead_min <= CORE_LEADS_MIN[1])
    yield "all", np.ones(len(lead_min), dtype=bool)
    for lead in leads_min:
        yield str(lead), lead_min == lead


def skill(sse, sse_ref):
    """Brier skill score from two sums of squared errors over the same rows; None if the reference's is 0."""
    return 1.0 - sse / sse_ref if sse_ref > 0 else None


def score_row(s):
    """One line of the score table from the per-day sums of one group ({name: (n_days,) array})."""
    n = s["n"].sum()
    scored = s["n"] > 0                                     # the days that have rows in this group
    # A day's two sums are over the same rows, so the lower sum is the lower Brier score.
    wins = int((s["calibrated"][scored] < s["climatology"][scored]).sum())
    low, high = metrics.bootstrap_bss(s["calibrated"], s["climatology"], N_RESAMPLES, BOOTSTRAP_SEED)
    return {
        "n": int(n),
        "base_rate": s["births"].sum() / n,
        **{f"brier_{name}": s[name].sum() / n for name in FORECASTS},
        "bss_calibrated_vs_climatology": skill(s["calibrated"].sum(), s["climatology"].sum()),
        "bss_calibrated_vs_climatology_interval95": [None if np.isnan(low) else low,
                                                     None if np.isnan(high) else high],
        "calibrated_beats_climatology": f"{wins} of {int(scored.sum())} days",
        "bss_calibrated_vs_zero": skill(s["calibrated"].sum(), s["zero"].sum()),
        "bss_raw_vs_climatology": skill(s["raw"].sum(), s["climatology"].sum()),
    }


def results_markdown(report):
    """docs/results.md as text: the score table of `report` (what main writes to test_report.json)."""
    def number(value, spec):
        return "-" if value is None else format(value, spec)

    def line(name, row):
        low, high = row["bss_calibrated_vs_climatology_interval95"]
        return (f"| {name} | {row['n']} | {row['base_rate']:.4%} | {row['brier_zero']:.3e} | "
                f"{row['brier_climatology']:.3e} | {row['brier_raw']:.3e} | {row['brier_calibrated']:.3e} | "
                f"{number(row['bss_calibrated_vs_climatology'], '.3f')} | "
                f"{number(low, '.3f')} to {number(high, '.3f')} | {row['calibrated_beats_climatology']} | "
                f"{number(row['bss_calibrated_vs_zero'], '.3f')} | "
                f"{number(row['bss_raw_vs_climatology'], '.3f')} |")

    days, scores = report["days"], report["scores"]
    held_out = f"{days['scored']} test days, held out"
    if days["missing"]:
        held_out = (f"{days['scored']} of the {days['scored'] + len(days['missing'])} test days, held out "
                    f"(no table for {', '.join(days['missing'])})")
    core = scores["core"]
    low, high = core["bss_calibrated_vs_climatology_interval95"]
    core_name = f"core: leads {CORE_LEADS_MIN[0]}-{CORE_LEADS_MIN[1]} min"
    interval = (f"{report['bootstrap']['resamples']} resamples of whole test days "
                f"(seed {report['bootstrap']['seed']})")
    lines = [
        "# Results: the birth model on the test days",
        "",
        (f"Written by `scripts/evaluate.py` on {report['generated_utc']} (commit `{report['git_commit']}`). "
         f"{held_out}: nothing was fitted or tuned on them."),
        "",
        (f"**Headline, {held_out}:** Brier skill score of the calibrated birth model against the "
         f"block-by-hour climatology at leads of {CORE_LEADS_MIN[0]}-{CORE_LEADS_MIN[1]} min: "
         f"**{number(core['bss_calibrated_vs_climatology'], '.3f')}** (95% bootstrap interval over test "
         f"days: {number(low, '.3f')} to {number(high, '.3f')}). The calibrated model had the lower Brier "
         f"score on {core['calibrated_beats_climatology']}."),
        "",
        f"Every number in this table: {held_out}.",
        "",
        ("| Leads | Rows | Base rate | Brier, zero | Brier, climatology | Brier, raw model | "
         "Brier, calibrated model | BSS, calibrated vs climatology (headline) | its 95% bootstrap interval | "
         "Calibrated beats climatology on | BSS, calibrated vs zero | BSS, raw vs climatology |"),
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        line(core_name, core),
        *(line(f"+{lead} min", row) for lead, row in scores["by_lead_min"].items()),
        line("all leads", scores["all"]),
        "",
        ("- One row is one 0.08 deg block (about 8 km) at one issue time and one lead. "
         "Base rate: the share of rows with a birth."),
        ("- Brier: the mean of (probability - outcome)^2 over the rows; lower is better. "
         "BSS (Brier skill score) = 1 - Brier / Brier of the reference; above 0 beats the reference."),
        ("- zero: no births, which is what advection alone forecasts; its Brier score equals the base rate. "
         "climatology: the birth rate of the block and UTC hour on the train days. "
         "raw: the model's own probability. calibrated: after the calibrator fitted on the validation days."),
        (f"- Interval: {interval}; each resample is scored as one data set "
         "(ratio of summed squared errors, not the mean of the days' scores)."),
        "",
        (f"Replay days ({', '.join(report['replay_days'])}) are test days. They were chosen before scoring, "
         "by the rule written above `replay:` in `config/days.yaml`."),
    ]
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description="Score the birth model on the test days: the final run")
    parser.add_argument("--reason", required=True, help="why the test days are scored now")
    parser.add_argument("--allow-missing-days", action="store_true",
                        help="score even if some test days of config/days.yaml have no table")
    args = parser.parse_args(argv)
    t_start = time.time()

    # The refusals, before anything of the test days is read.
    days_yaml = yaml.safe_load(DAYS_FILE.read_text())
    if not days_yaml["replay"]:
        raise SystemExit(f"replay in {DAYS_FILE} is empty: choose the replay days first "
                         "(scripts/select_replay_days.py --write) and commit the file.")
    if not is_committed(REPO_ROOT, DAYS_FILE):
        raise SystemExit(f"{DAYS_FILE} has uncommitted changes (or git cannot tell): commit the replay days "
                         "before any test score exists.")
    absent = [name for name in ARTIFACTS if not (ARTIFACTS_DIR / name).exists()]
    if absent:
        raise SystemExit(f"{ARTIFACTS_DIR}: {', '.join(absent)} not found: run scripts/train_birth.py first")
    report_train = json.loads((ARTIFACTS_DIR / "report.json").read_text())
    manifests = {}
    for split, flags in (("train", ""), ("test", " --final")):
        path = data_dir() / "tables" / split / "manifest.json"
        if not path.exists():
            raise SystemExit(f"{path} not found: run scripts/build_tables.py --split {split}{flags} first")
        manifests[split] = json.loads(path.read_text())
    if report_train["tables"]["train"]["git_commit"] != manifests["train"]["git_commit"]:
        # The train manifest stands for the model's features and label rules in the checks below.
        raise SystemExit("The train tables were rebuilt since training (report.json: "
                         f"{report_train['tables']['train']['git_commit']}, manifest: "
                         f"{manifests['train']['git_commit']}): the model was trained on other train "
                         "tables; retrain or restore them.")
    train_rules, test_rules = manifests["train"]["rules"], manifests["test"]["rules"]
    differ = [key for key in ("feature_names", "features", "labels_rules")
              if train_rules[key] != test_rules[key]]
    if differ:
        raise SystemExit(f"The train and test tables were built differently ({', '.join(differ)}). "
                         "The model cannot be scored on these test tables.")
    if test_rules["feature_names"] != report_train["feature_names"]:
        raise SystemExit("The test tables do not have the features the model was trained with "
                         "(feature_names in artifacts/birth/report.json).")
    if test_rules["negative_fraction"] != 1:
        raise SystemExit("The test tables are thinned (negative fraction "
                         f"{test_rules['negative_fraction']}); scoring needs complete days.")
    test_days = sorted(manifests["test"]["days"])
    missing = [day for day in days_yaml["test"] if day not in manifests["test"]["days"]]
    if not test_days:
        raise SystemExit("The test tables manifest lists no day.")
    if missing and not args.allow_missing_days:
        raise SystemExit(f"No table for {len(missing)} of the {len(days_yaml['test'])} test days "
                         f"({', '.join(missing)}). Build them, or pass --allow-missing-days to score "
                         "the rest.")

    commit = git_commit(REPO_ROOT)
    log_test_opening(data_dir() / "test_opened.json", "scripts/evaluate.py",
                     sys.argv[1:] if argv is None else argv, args.reason, commit)

    booster = xgboost.Booster(model_file=ARTIFACTS_DIR / "model.json")
    calibrator = Calibrator.from_npz(ARTIFACTS_DIR / "calibration.npz")
    climatology = Climatology.from_npz(ARTIFACTS_DIR / "climatology.npz")
    # The clock settings the climatology was fitted with, so a row gets the hour it was trained for.
    archive_cfg = report_train["settings"]["archive"]
    label_rules = test_rules["labels_rules"]
    leads_min = [lead * label_rules["cadence_min"] for lead in label_rules["leads"]]
    test_dir = data_dir() / "tables" / "test"

    # Sampling pass: the reliability bins need their edges before rows can be sorted into them.
    print(f"Scoring {len(test_days)} test days. Sampling pass ...", flush=True)
    rng = np.random.default_rng(0)
    sample = []
    for day in test_days:
        x = load_table(test_dir / f"{day}.npz")["X"]
        p_raw = birth_model.predict_birth(booster, x[rng.random(len(x)) < EDGE_SAMPLE_FRACTION])
        sample.append(calibrator.predict(p_raw))
    sample = np.concatenate(sample)
    if len(sample) < 2:
        raise SystemExit("The test tables are too small for the reliability bins.")
    bins = birth_model.empty_bins(birth_model.quantile_edges(sample, RELIABILITY_BINS))

    # Scoring pass. Per group and per day: rows, births, and each forecast's sum of squared errors.
    # Sums, not means, so that days of any size add up; the days stay apart for the bootstrap.
    names = ["core", "all", *map(str, leads_min)]
    sums = {name: {key: np.zeros(len(test_days)) for key in ("n", "births", *FORECASTS)} for name in names}
    for i, day in enumerate(test_days):
        table = load_table(test_dir / f"{day}.npz")
        y = table["y"].astype(float)
        p_raw = birth_model.predict_birth(booster, table["X"])
        p_cal = calibrator.predict(p_raw)
        hour = birth_model.target_hour(table["t0_slot"], table["lead_min"],
                                       archive_cfg["storm_day_start_hour_utc"], archive_cfg["cadence_min"])
        forecasts = {"zero": np.zeros(len(y)), "raw": p_raw, "calibrated": p_cal,
                     "climatology": climatology.predict(table["block_row"], table["block_col"], hour)}
        squared_error = {name: (forecasts[name] - y) ** 2 for name in FORECASTS}
        birth_model.add_to_bins(bins, p_cal, y)
        for name, rows in groups(table["lead_min"], leads_min):
            s = sums[name]
            s["n"][i], s["births"][i] = rows.sum(), y[rows].sum()
            for forecast in FORECASTS:
                s[forecast][i] = squared_error[forecast][rows].sum()
        print(f"[{i + 1}/{len(test_days)}] {day}  {len(y)} rows", flush=True)

    def day_scores(s, i):
        """Day number i of one group: its rows and, if it has any, the Brier score of each forecast."""
        n = int(s["n"][i])
        return {"n": n, **({f"brier_{name}": s[name][i] / n for name in FORECASTS} if n else {})}

    scores = {"core": score_row(sums["core"]), "all": score_row(sums["all"]),
              "by_lead_min": {str(lead): score_row(sums[str(lead)]) for lead in leads_min
                              if sums[str(lead)]["n"].sum()}}
    filled = bins.count > 0
    report = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": commit,
        "reason": args.reason,
        "what": "birth probability per 0.08 deg block (about 8 km), issue time and lead; "
                "test days, held out",
        "days": {"scored": len(test_days), "missing": missing, "list": test_days},
        "replay_days": days_yaml["replay"],
        "model": {"git_commit": report_train["git_commit"], "generated_utc": report_train["generated_utc"],
                  "best_iteration": report_train["best_iteration"]},
        "tables": {split: {"git_commit": manifests[split]["git_commit"],
                           "negative_fraction": manifests[split]["rules"]["negative_fraction"]}
                   for split in ("train", "test")},
        "core_leads_min": list(CORE_LEADS_MIN),
        "forecasts": {"zero": "no births: advection alone", "climatology": "block x UTC hour, train days",
                      "raw": "the birth model",
                      "calibrated": "the birth model, calibrated on validation days"},
        "headline": "scores.core.bss_calibrated_vs_climatology",
        "bootstrap": {"resamples": N_RESAMPLES, "seed": BOOTSTRAP_SEED, "interval": "2.5% to 97.5%",
                      "unit": "test day",
                      "statistic": "1 - summed squared error of calibrated / of climatology, "
                                   "over the resampled days"},
        "scores": scores,
        "by_day": {day: {name: day_scores(sums[name], i) for name in ("core", "all")}
                   for i, day in enumerate(test_days)},
        "reliability": {"what": "calibrated model, test days: bins of about equal row count",
                        "edge_sample_rows": len(sample),
                        "mean_predicted": (bins.sum_p[filled] / bins.count[filled]).tolist(),
                        "observed_share": (bins.sum_y[filled] / bins.count[filled]).tolist(),
                        "count": bins.count[filled].astype(int).tolist()},
    }
    write_json(ARTIFACTS_DIR / "test_report.json", report)
    text = results_markdown(report)
    RESULTS_PATH.write_text(text)

    print()
    print(text)
    print(f"Wrote {ARTIFACTS_DIR / 'test_report.json'} and {RESULTS_PATH} "
          f"in {(time.time() - t_start) / 60:.1f} min.")


if __name__ == "__main__":
    main()
