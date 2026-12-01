"""Score the birth model on the held-out test days: the final evaluation.

    python scripts/evaluate.py --reason "final evaluation for the submission"
    python scripts/evaluate.py --split validation       # the same scores on the validation days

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
      ranking, for calibrated and for the climatology (metrics.ScoreBins, auc, capture):
        capture at the top 1% and the top 5%: of the group's births, the share in the 1% (5%) of
            its rows with the highest forecast. CALIBRATED AT 1% IN THE CORE GROUP IS THE HEADLINE,
            fixed in docs/design.md (decision log, 2026-12-01) before the test days were opened.
            Births are a few in 10,000 rows, so a Brier skill score stays near 0 even for a
            forecast that concentrates births well; capture says where to look
        lift = capture / top fraction (1 = no skill), and ROC AUC
        the headline's 95% bootstrap interval over days (metrics.bootstrap_ratio, 1000 resamples,
            seed 0): the boundary probability of the top 1% is the one of all rows and stays
            fixed; each day brings its births above it and all its births
      Brier:
        rows, births, base rate (the share of rows with a birth), the Brier score of each forecast
        BSS of calibrated against the climatology. BSS = 1 - Brier / Brier of the reference;
            above 0 beats the reference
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
bins and of the score bins) and the scoring pass. Writes

    artifacts/birth/test_report.json    every number, per-day scores, the reliability bins
    docs/results.md                     the headline sentence and the score tables; the same
                                        text is printed

--split validation gives the same scores for the validation days (data/tables/validation/). It
needs no --reason and no replay days, adds no record to data/test_opened.json, writes
artifacts/birth/validation_scores.json, and leaves docs/results.md alone. The calibrator was
fitted on the validation days, so the calibrated Brier scores there are in-sample (ranking scores
hardly change under calibration, which keeps the order of the rows). Validation days without a
table are listed in the output, not refused.

The script refuses to run unless
    (test only) replay in config/days.yaml is not empty and the file is committed (no difference
        to HEAD): the replay days must be on the record before any test score exists
    the four files of artifacts/birth/ exist
    the train tables on disk are the ones the model was trained on: the commit in their
        manifest equals the one report.json stored at training
    the test tables were built with the feature names, feature settings and label rules of the
        train tables, have the feature names the model was trained with, and are complete
    (test only) every test day of config/days.yaml has a table (--allow-missing-days scores the
        rest and says so in both outputs)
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
RANKED = ("calibrated", "climatology")      # the forecasts that get ranking scores: AUC and capture
TOP_FRACTIONS = (0.01, 0.05)    # capture at the top 1% and 5% of rows; the first one is the headline
N_RESAMPLES, BOOTSTRAP_SEED = 1000, 0
RELIABILITY_BINS = 20
EDGE_SAMPLE_FRACTION = 0.01     # share of the rows whose probabilities set the bin edges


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
        "births": int(s["births"].sum()),
        "base_rate": s["births"].sum() / n,
        **{f"brier_{name}": s[name].sum() / n for name in FORECASTS},
        "bss_calibrated_vs_climatology": skill(s["calibrated"].sum(), s["climatology"].sum()),
        "bss_calibrated_vs_climatology_interval95": [None if np.isnan(low) else low,
                                                     None if np.isnan(high) else high],
        "calibrated_beats_climatology": f"{wins} of {int(scored.sum())} days",
        "bss_calibrated_vs_zero": skill(s["calibrated"].sum(), s["zero"].sum()),
        "bss_raw_vs_climatology": skill(s["raw"].sum(), s["climatology"].sum()),
    }


def top_name(top_fraction):
    """The name of a top fraction in the keys of a score row: 0.01 -> "top1", 0.05 -> "top5"."""
    return f"top{top_fraction * 100:g}"


def ranking_row(bins):
    """The ranking scores of one group from its {forecast: metrics.ScoreBins}, for each forecast of RANKED:

    auc_<forecast>, and for each of TOP_FRACTIONS capture_<top>_<forecast> (the share of the group's
    births in that share of its rows with the highest forecast), lift_<top>_<forecast> (capture /
    top fraction: 1 is no skill) and threshold_<top>_<forecast> (the probability at the boundary).
    None where the group has no birth.
    """
    row = {}
    for forecast in RANKED:
        area = metrics.auc(bins[forecast])
        row[f"auc_{forecast}"] = None if np.isnan(area) else area
        for top_fraction in TOP_FRACTIONS:
            share, threshold = metrics.capture(bins[forecast], top_fraction)
            name = top_name(top_fraction)
            row[f"capture_{name}_{forecast}"] = None if np.isnan(share) else share
            row[f"lift_{name}_{forecast}"] = None if np.isnan(share) else share / top_fraction
            row[f"threshold_{name}_{forecast}"] = threshold
    return row


def results_markdown(report):
    """The scores of `report` (what main writes as JSON) as Markdown text; for the test days it is
    docs/results.md."""
    def number(value, spec):
        return "-" if value is None else format(value, spec)

    def span(low, high, spec, scale=1.0):
        """An interval as "a-b"; "a to b" if an end is negative, where a hyphen would read as a minus."""
        if low is None or high is None:
            return "-"
        joiner = " to " if low < 0 or high < 0 else "-"
        return f"{format(low * scale, spec)}{joiner}{format(high * scale, spec)}"

    def share(row, top, forecast):
        """A capture with its lift, e.g. "20.2% (20.2x)"."""
        capture, lift = row[f"capture_{top}_{forecast}"], row[f"lift_{top}_{forecast}"]
        return "-" if capture is None else f"{capture:.1%} ({lift:.1f}x)"

    def ranking_line(name, row):
        return (f"| {name} | {row['n']} | {row['births']} | {number(row['auc_calibrated'], '.3f')} | "
                f"{number(row['auc_climatology'], '.3f')} | {share(row, 'top1', 'calibrated')} | "
                f"{share(row, 'top1', 'climatology')} | {share(row, 'top5', 'calibrated')} | "
                f"{share(row, 'top5', 'climatology')} |")

    def brier_line(name, row):
        low, high = row["bss_calibrated_vs_climatology_interval95"]
        return (f"| {name} | {row['n']} | {row['base_rate']:.4%} | {row['brier_zero']:.3e} | "
                f"{row['brier_climatology']:.3e} | {row['brier_raw']:.3e} | {row['brier_calibrated']:.3e} | "
                f"{number(row['bss_calibrated_vs_climatology'], '.3f')} | "
                f"{number(low, '.3f')} to {number(high, '.3f')} | {row['calibrated_beats_climatology']} | "
                f"{number(row['bss_calibrated_vs_zero'], '.3f')} | "
                f"{number(row['bss_raw_vs_climatology'], '.3f')} |")

    days, scores, test = report["days"], report["scores"], report["split"] == "test"
    # Two wordings of the same days: in a sentence, and as the label of a table.
    if test:
        in_sentence, label = f"{days['scored']} held-out test days", f"{days['scored']} test days, held out"
        if days["missing"]:
            of_all = f"{days['scored']} of the {days['scored'] + len(days['missing'])}"
            in_sentence = f"{of_all} held-out test days"
            label = f"{of_all} test days, held out (no table for {', '.join(days['missing'])})"
    else:
        in_sentence = label = f"{days['scored']} validation days"
    core = scores["core"]
    core_text = f"{CORE_LEADS_MIN[0]}-{CORE_LEADS_MIN[1]} min"
    rows = [(f"core: leads {core_text}", core),
            *((f"+{lead} min", row) for lead, row in scores["by_lead_min"].items()),
            ("all leads", scores["all"])]
    boot = report["bootstrap"]
    resamples = f"{boot['resamples']} resamples of whole days (seed {boot['seed']})"
    lines = [
        f"# {'Results' if test else 'Validation scores'}: the birth model on the {report['split']} days",
        "",
        (f"**At {core_text} on {in_sentence}, the 1% of blocks the birth model ranks highest held "
         f"{number(core['capture_top1_calibrated'], '.1%')} "
         f"(95% {span(*core['capture_top1_calibrated_interval95'], '.1f', scale=100)}) of new storms; "
         f"climatology's top 1% held {number(core['capture_top1_climatology'], '.1%')}.** "
         f"ROC AUC: model {number(core['auc_calibrated'], '.3f')}, "
         f"climatology {number(core['auc_climatology'], '.3f')}. "
         f"Brier skill vs climatology: {number(core['bss_calibrated_vs_climatology'], '.3f')} "
         f"({span(*core['bss_calibrated_vs_climatology_interval95'], '.3f')}) "
         f"(small by nature for events this rare: about {core['base_rate'] * 10000:.0f} in 10,000 rows)."),
        "",
        (f"Written by `scripts/evaluate.py` on {report['generated_utc']} (commit `{report['git_commit']}`). "
         + (f"{label}: nothing was fitted or tuned on them." if test else
            f"{label}: the calibrator was fitted on these days, so the calibrated Brier scores are "
            "in-sample and optimistic. This is not the test result.")),
        "",
        f"Ranking. Every number in this table: {label}.",
        "",
        ("| Leads | Rows | Births | ROC AUC, model | ROC AUC, climatology | Births in the model's top 1% of "
         "rows (lift) | in climatology's top 1% (lift) | in the model's top 5% (lift) | "
         "in climatology's top 5% (lift) |"),
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        *(ranking_line(name, row) for name, row in rows),
        "",
        f"Brier scores. Every number in this table: {label}.",
        "",
        ("| Leads | Rows | Base rate | Brier, zero | Brier, climatology | Brier, raw model | "
         "Brier, calibrated model | BSS, calibrated vs climatology | its 95% bootstrap interval | "
         "Calibrated beats climatology on | BSS, calibrated vs zero | BSS, raw vs climatology |"),
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        *(brier_line(name, row) for name, row in rows),
        "",
        ("- One row is one 0.08 deg block (about 8 km) at one issue time and one lead. "
         "Base rate: the share of rows with a birth. \"model\" is the calibrated birth model."),
        ("- Births in the top 1%: of all births in that group of rows, the share that fell in the 1% of its "
         "rows with the highest forecast. Lift is that share divided by 1% (or 5%): 1.0x is a forecast with "
         "no skill. Rows that share a probability at the boundary count in proportion."),
        ("- ROC AUC: the chance that a row with a birth has a higher forecast than a row without; "
         "0.5 is no skill. Counted from 20000 bins of forecast probability, not from a full sort."),
        ("- Brier: the mean of (probability - outcome)^2 over the rows; lower is better. "
         "BSS (Brier skill score) = 1 - Brier / Brier of the reference; above 0 beats the reference."),
        ("- zero: no births, which is what advection alone forecasts; its Brier score equals the base rate. "
         "climatology: the birth rate of the block and UTC hour on the train days. "
         "raw: the model's own probability. calibrated: after the calibrator fitted on the validation days."),
        (f"- Intervals: {resamples}; each resample is scored as one data set (ratio of sums, not the mean of "
         "the days' scores). For the top 1%, the boundary probability stays the one of all rows."),
    ]
    if test:
        lines += ["", (f"Replay days ({', '.join(report['replay_days'])}) are test days. They were chosen "
                       "before scoring, by the rule written above `replay:` in `config/days.yaml`.")]
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description="Score the birth model on the test days (the final run), "
                                                 "or on the validation days")
    parser.add_argument("--split", choices=("test", "validation"), default="test",
                        help="test (default): the final evaluation; validation: the same scores on the "
                             "validation days, with no record and no docs/results.md")
    parser.add_argument("--reason", help="why the test days are scored now (required for --split test)")
    parser.add_argument("--allow-missing-days", action="store_true",
                        help="score even if some test days of config/days.yaml have no table")
    args = parser.parse_args(argv)
    split, test = args.split, args.split == "test"
    if test and not args.reason:
        parser.error("--reason is required to score the test days")
    t_start = time.time()

    # The refusals, before anything of the scored days is read.
    days_yaml = yaml.safe_load(DAYS_FILE.read_text())
    if test and not days_yaml["replay"]:
        raise SystemExit(f"replay in {DAYS_FILE} is empty: choose the replay days first "
                         "(scripts/select_replay_days.py --write) and commit the file.")
    if test and not is_committed(REPO_ROOT, DAYS_FILE):
        raise SystemExit(f"{DAYS_FILE} has uncommitted changes (or git cannot tell): commit the replay days "
                         "before any test score exists.")
    absent = [name for name in ARTIFACTS if not (ARTIFACTS_DIR / name).exists()]
    if absent:
        raise SystemExit(f"{ARTIFACTS_DIR}: {', '.join(absent)} not found: run scripts/train_birth.py first")
    report_train = json.loads((ARTIFACTS_DIR / "report.json").read_text())
    manifests = {}
    for name, flags in (("train", ""), (split, " --final" if test else "")):
        path = data_dir() / "tables" / name / "manifest.json"
        if not path.exists():
            raise SystemExit(f"{path} not found: run scripts/build_tables.py --split {name}{flags} first")
        manifests[name] = json.loads(path.read_text())
    if report_train["tables"]["train"]["git_commit"] != manifests["train"]["git_commit"]:
        # The train manifest stands for the model's features and label rules in the checks below.
        raise SystemExit("The train tables were rebuilt since training (report.json: "
                         f"{report_train['tables']['train']['git_commit']}, manifest: "
                         f"{manifests['train']['git_commit']}): the model was trained on other train "
                         "tables; retrain or restore them.")
    train_rules, rules = manifests["train"]["rules"], manifests[split]["rules"]
    differ = [key for key in ("feature_names", "features", "labels_rules") if train_rules[key] != rules[key]]
    if differ:
        raise SystemExit(f"The train and {split} tables were built differently ({', '.join(differ)}). "
                         f"The model cannot be scored on these {split} tables.")
    if rules["feature_names"] != report_train["feature_names"]:
        raise SystemExit(f"The {split} tables do not have the features the model was trained with "
                         "(feature_names in artifacts/birth/report.json).")
    if rules["negative_fraction"] != 1:
        raise SystemExit(f"The {split} tables are thinned (negative fraction "
                         f"{rules['negative_fraction']}); scoring needs complete days.")
    days = sorted(manifests[split]["days"])
    missing = [day for day in days_yaml[split] if day not in manifests[split]["days"]]
    if not days:
        raise SystemExit(f"The {split} tables manifest lists no day.")
    if test and missing and not args.allow_missing_days:
        raise SystemExit(f"No table for {len(missing)} of the {len(days_yaml['test'])} test days "
                         f"({', '.join(missing)}). Build them, or pass --allow-missing-days to score "
                         "the rest.")

    commit = git_commit(REPO_ROOT)
    if test:
        log_test_opening(data_dir() / "test_opened.json", "scripts/evaluate.py",
                         sys.argv[1:] if argv is None else argv, args.reason, commit)

    booster = xgboost.Booster(model_file=ARTIFACTS_DIR / "model.json")
    calibrator = Calibrator.from_npz(ARTIFACTS_DIR / "calibration.npz")
    climatology = Climatology.from_npz(ARTIFACTS_DIR / "climatology.npz")
    # The clock settings the climatology was fitted with, so a row gets the hour it was trained for.
    archive_cfg = report_train["settings"]["archive"]
    label_rules = rules["labels_rules"]
    leads_min = [lead * label_rules["cadence_min"] for lead in label_rules["leads"]]
    tables_dir = data_dir() / "tables" / split

    def climatology_of(table):
        """The climatological probability of every row of a table."""
        hour = birth_model.target_hour(table["t0_slot"], table["lead_min"],
                                       archive_cfg["storm_day_start_hour_utc"], archive_cfg["cadence_min"])
        return climatology.predict(table["block_row"], table["block_col"], hour)

    # Sampling pass: the bins need their edges before rows can be counted into them. One sample of
    # rows gives the edges of the reliability bins and, per ranked forecast, of the score bins.
    print(f"Scoring {len(days)} {split} days. Sampling pass ...", flush=True)
    rng = np.random.default_rng(0)
    sample = {forecast: [] for forecast in RANKED}
    for day in days:
        table = load_table(tables_dir / f"{day}.npz")
        picked = rng.random(len(table["y"])) < EDGE_SAMPLE_FRACTION
        p_raw = birth_model.predict_birth(booster, table["X"][picked])
        sample["calibrated"].append(calibrator.predict(p_raw))
        sample["climatology"].append(climatology_of({name: table[name][picked] for name in COLUMNS}))
    sample = {forecast: np.concatenate(values) for forecast, values in sample.items()}
    if len(sample["calibrated"]) < 2:
        raise SystemExit(f"The {split} tables are too small for the bins.")
    bins = birth_model.empty_bins(birth_model.quantile_edges(sample["calibrated"], RELIABILITY_BINS))
    edges = {forecast: metrics.score_edges(sample[forecast]) for forecast in RANKED}

    # Scoring pass. Per group and per day: rows, births, and each forecast's sum of squared errors.
    # Sums, not means, so that days of any size add up; the days stay apart for the bootstrap.
    # Per group, over all days: rows and births per bin of forecast probability, for AUC and capture.
    names = ["core", "all", *map(str, leads_min)]
    sums = {name: {key: np.zeros(len(days)) for key in ("n", "births", *FORECASTS)} for name in names}
    ranked = {name: {forecast: metrics.ScoreBins(edges[forecast]) for forecast in RANKED} for name in names}
    # The headline's bootstrap needs each day's births per bin: core group, calibrated model.
    core_births = np.zeros((len(days), len(ranked["core"]["calibrated"].births)))
    for i, day in enumerate(days):
        table = load_table(tables_dir / f"{day}.npz")
        y = table["y"].astype(float)
        p_raw = birth_model.predict_birth(booster, table["X"])
        p_cal = calibrator.predict(p_raw)
        forecasts = {"zero": np.zeros(len(y)), "raw": p_raw, "calibrated": p_cal,
                     "climatology": climatology_of(table)}
        squared_error = {name: (forecasts[name] - y) ** 2 for name in FORECASTS}
        birth_model.add_to_bins(bins, p_cal, y)
        births_before = ranked["core"]["calibrated"].births.copy()
        for name, rows in groups(table["lead_min"], leads_min):
            s = sums[name]
            s["n"][i], s["births"][i] = rows.sum(), y[rows].sum()
            for forecast in FORECASTS:
                s[forecast][i] = squared_error[forecast][rows].sum()
            for forecast in RANKED:
                ranked[name][forecast].add(forecasts[forecast][rows], y[rows])
        core_births[i] = ranked["core"]["calibrated"].births - births_before
        print(f"[{i + 1}/{len(days)}] {day}  {len(y)} rows", flush=True)

    def day_scores(s, i):
        """Day number i of one group: its rows and, if it has any, the Brier score of each forecast."""
        n = int(s["n"][i])
        return {"n": n, **({f"brier_{name}": s[name][i] / n for name in FORECASTS} if n else {})}

    scores = {name: {**score_row(sums[name]), **ranking_row(ranked[name])}
              for name in names if sums[name]["n"].sum()}
    # The headline's interval: the boundary of the top 1% stays the one of all rows; each day brings
    # its births above it and all its births, and days are resampled.
    headline_top = TOP_FRACTIONS[0]
    core_top_births = core_births @ metrics.top_weights(ranked["core"]["calibrated"], headline_top)
    low, high = metrics.bootstrap_ratio(core_top_births, sums["core"]["births"], N_RESAMPLES, BOOTSTRAP_SEED)
    headline = f"capture_{top_name(headline_top)}_calibrated"
    scores["core"][f"{headline}_interval95"] = [None if np.isnan(low) else low,
                                                None if np.isnan(high) else high]
    scores = {"core": scores["core"], "all": scores["all"],
              "by_lead_min": {str(lead): scores[str(lead)] for lead in leads_min if str(lead) in scores}}
    by_day = {day: {name: day_scores(sums[name], i) for name in ("core", "all")}
              for i, day in enumerate(days)}
    for i, day in enumerate(days):
        by_day[day]["core"].update({"births": int(sums["core"]["births"][i]),
                                    f"births_in_{top_name(headline_top)}_calibrated": core_top_births[i]})
    filled = bins.count > 0
    report = {
        "split": split,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": commit,
        "reason": args.reason,
        "what": "birth probability per 0.08 deg block (about 8 km), issue time and lead; "
                + ("test days, held out" if test else
                   "validation days: the calibrator was fitted on them, so calibrated Brier scores are "
                   "in-sample"),
        "days": {"scored": len(days), "missing": missing, "list": days},
        **({"replay_days": days_yaml["replay"]} if test else {}),
        "model": {"git_commit": report_train["git_commit"], "generated_utc": report_train["generated_utc"],
                  "best_iteration": report_train["best_iteration"]},
        "tables": {name: {"git_commit": manifests[name]["git_commit"],
                          "negative_fraction": manifests[name]["rules"]["negative_fraction"]}
                   for name in ("train", split)},
        "core_leads_min": list(CORE_LEADS_MIN),
        "forecasts": {"zero": "no births: advection alone", "climatology": "block x UTC hour, train days",
                      "raw": "the birth model",
                      "calibrated": "the birth model, calibrated on validation days"},
        "headline": f"scores.core.{headline}",
        "ranking": {"forecasts": list(RANKED), "top_fractions": list(TOP_FRACTIONS),
                    "bins": {forecast: len(edges[forecast]) - 1 for forecast in RANKED},
                    "edge_sample_rows": len(sample["calibrated"]),
                    "what": "rows and births counted in bins of forecast probability; rows in one bin "
                            "count as equal"},
        "bootstrap": {"resamples": N_RESAMPLES, "seed": BOOTSTRAP_SEED, "interval": "2.5% to 97.5%",
                      "unit": f"{split} day",
                      "statistic": "ratio of sums over the resampled days. BSS: 1 - summed squared error of "
                                   "calibrated / of climatology. Capture: births above the boundary of all "
                                   "rows / births"},
        "scores": scores,
        "by_day": by_day,
        "reliability": {"what": f"calibrated model, {split} days: bins of about equal row count",
                        "edge_sample_rows": len(sample["calibrated"]),
                        "mean_predicted": (bins.sum_p[filled] / bins.count[filled]).tolist(),
                        "observed_share": (bins.sum_y[filled] / bins.count[filled]).tolist(),
                        "count": bins.count[filled].astype(int).tolist()},
    }
    text = results_markdown(report)
    if test:
        write_json(ARTIFACTS_DIR / "test_report.json", report)
        RESULTS_PATH.write_text(text)
        wrote = f"{ARTIFACTS_DIR / 'test_report.json'} and {RESULTS_PATH}"
    else:
        write_json(ARTIFACTS_DIR / "validation_scores.json", report)
        wrote = f"{ARTIFACTS_DIR / 'validation_scores.json'} (docs/results.md is for the test days only)"

    print()
    print(text)
    print(f"Wrote {wrote} in {(time.time() - t_start) / 60:.1f} min.")


if __name__ == "__main__":
    main()
