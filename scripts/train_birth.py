"""Train the birth model on the train tables and score it on the validation tables.

    python scripts/train_birth.py

Reads the feature tables that scripts/build_tables.py wrote (data/tables/train and
data/tables/validation; the days come from their manifests) and writes

    artifacts/birth/
        model.json          the XGBoost classifier, cut back to its best iteration
        calibration.npz     the calibrator: raw probability -> calibrated probability (x, y), and
                            the bins it was fitted from: bin_edges, bin_count, bin_mean_raw,
                            bin_birth_share. The bins come from the first validation pass, so
                            they are the OUT-OF-SAMPLE reliability of the RAW model: how often a
                            birth followed each level of raw probability on the validation days
        climatology.npz     birth rate per block and UTC hour, from the train days
        report.json         what was trained on what, and the scores below

Steps
    1. Train days, sorted: every birth_model.early_stop_every_nth_day-th one is set aside for
       early stopping only; the model is fitted on the rest. The climatology uses all train days.
    2. The classifier is trained (birth_model.train_birth_model).
    3. Validation days, one at a time so they never sit in memory together:
         sampling pass   the raw probabilities of 1% of the rows, for the calibrator's bin edges
         first pass      raw and climatological probabilities; Brier scores; the calibrator's bins
         (the calibrator is fitted from the bins)
         second pass     the Brier score of the calibrated probabilities

How to read the scores
    Brier skill score (BSS) = 1 - Brier / Brier of the climatology. Above 0 beats the climatology.
    raw          out-of-sample: the validation days took no part in fitting the model or the
                 climatology.
    calibrated   in-sample on validation, optimistic: the calibrator was fitted on these same days.
                 The honest number for the calibrated model comes from the test days, at the end.
    Scores are given for all leads together and per lead, with the number of validation days on
    which the raw model beat the climatology.

The script stops if the train and validation tables were built with different features, feature
settings or label rules, if the tables do not have the features of this code (features.FEATURE_NAMES),
or if the validation tables are not complete (negative fraction 1).

Test days are never read here.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from stormlattice import birth_model, features, metrics
from stormlattice.birth_model import Calibrator, Climatology
from stormlattice.config import data_dir, settings
from stormlattice.jobs import git_commit, write_json

REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = REPO_ROOT / "artifacts" / "birth"
COLUMNS = ("X", "y", "w", "t0_slot", "lead_min", "block_row", "block_col")
EDGE_SAMPLE_FRACTION = 0.01     # share of validation rows whose raw probability sets the bin edges
LABELS = {
    "raw": "out-of-sample",
    "calibrated": "in-sample on validation, optimistic",
}


def model_settings(settings):
    """The birth_model section of settings.yaml."""
    return dict(settings["birth_model"])


def load_table(path):
    """One day's table (scripts/build_tables.py) as a dict of arrays."""
    with np.load(path) as f:
        return {name: f[name] for name in COLUMNS}


def stack_days(tables_dir, days, manifest):
    """The tables of `days` under one another: a dict of arrays, in the order of `days`.

    The arrays are made once at their final size (the manifest knows the rows of each day), so
    the tables are never held twice.
    """
    n = sum(manifest["days"][day]["rows"] for day in days)
    out = None
    start = 0
    for day in days:
        table = load_table(tables_dir / f"{day}.npz")
        stop = start + len(table["y"])
        if len(table["y"]) != manifest["days"][day]["rows"]:
            raise ValueError(f"{tables_dir / day}.npz has {len(table['y'])} rows, its manifest says "
                             f"{manifest['days'][day]['rows']}")
        if out is None:
            out = {name: np.empty((n, *a.shape[1:]), dtype=a.dtype) for name, a in table.items()}
        for name in COLUMNS:
            out[name][start:stop] = table[name]
        start = stop
    return out


def hours(table, cfg):
    """UTC hour of the target time of every row of a table."""
    return birth_model.target_hour(table["t0_slot"], table["lead_min"],
                                   cfg["archive"]["storm_day_start_hour_utc"], cfg["archive"]["cadence_min"])


def lead_groups(lead_min, leads_min):
    """("all", every row) and then (lead, the rows of that lead), for the score table."""
    yield "all", slice(None)
    for lead in leads_min:
        yield lead, lead_min == lead


def score_row(s):
    """One line of the score table from the sums of one group of rows."""
    brier_clim, brier_raw, brier_cal = (s[name] / s["n"] for name in ("sse_clim", "sse_raw", "sse_cal"))
    return {
        "n": int(s["n"]),
        "base_rate": s["births"] / s["n"],
        "brier_climatology": brier_clim,
        "brier_raw": brier_raw,
        "bss_raw_vs_climatology": 1 - brier_raw / brier_clim,
        "brier_calibrated": brier_cal,
        "bss_calibrated_vs_climatology": 1 - brier_cal / brier_clim,
        "raw_beats_climatology": f"{int(s['raw_wins'])} of {int(s['days'])} days",
    }


def main(argv=None):
    argparse.ArgumentParser(description="Train the birth model and score it on the validation days"
                            ).parse_args(argv)
    t_start = time.time()
    cfg = settings()
    params = model_settings(cfg)

    manifests = {}
    for split in ("train", "validation"):
        path = data_dir() / "tables" / split / "manifest.json"
        if not path.exists():
            raise SystemExit(f"{path} not found: run scripts/build_tables.py --split {split} first")
        manifests[split] = json.loads(path.read_text())
    train_rules, val_rules = manifests["train"]["rules"], manifests["validation"]["rules"]
    differ = [key for key in ("feature_names", "features", "labels_rules")
              if train_rules[key] != val_rules[key]]
    if differ:
        raise SystemExit("The train and validation tables were built differently "
                         f"({', '.join(differ)}). Rebuild one of them.")
    names = train_rules["feature_names"]
    if names != features.FEATURE_NAMES:
        raise SystemExit("The tables do not have the features of this code (features.FEATURE_NAMES). "
                         "Rebuild the tables.")
    if val_rules["negative_fraction"] != 1:
        raise SystemExit("The validation tables are thinned (negative fraction "
                         f"{val_rules['negative_fraction']}); calibration needs complete days.")
    label_rules = train_rules["labels_rules"]
    leads_min = [lead * label_rules["cadence_min"] for lead in label_rules["leads"]]

    # 1. Train days: every nth one for early stopping, the rest to fit on.
    train_dir, val_dir = data_dir() / "tables" / "train", data_dir() / "tables" / "validation"
    train_days, val_days = sorted(manifests["train"]["days"]), sorted(manifests["validation"]["days"])
    nth = params["early_stop_every_nth_day"]
    es_days = train_days[nth - 1::nth]
    fit_days = [day for day in train_days if day not in es_days]
    if not es_days or not fit_days or not val_days:
        raise SystemExit(f"Too few days: {len(fit_days)} to fit on, {len(es_days)} for early stopping "
                         f"(every {nth}th of {len(train_days)} train days), {len(val_days)} for validation.")
    print(f"Train: {len(fit_days)} days to fit on, {len(es_days)} for early stopping. "
          f"Validation: {len(val_days)} days.", flush=True)
    fit = stack_days(train_dir, fit_days, manifests["train"])
    es = stack_days(train_dir, es_days, manifests["train"])

    # The climatology is the reference forecast: all train rows, with their weights.
    both = {name: np.concatenate([fit[name], es[name]]) for name in ("block_row", "block_col", "y", "w")}
    climatology = Climatology.fit(both["block_row"], both["block_col"],
                                  np.concatenate([hours(fit, cfg), hours(es, cfg)]), both["y"], both["w"],
                                  tuple(label_rules["region_shape"]), params["climatology_prior_rows"])
    del both

    # 2. The classifier.
    n_fit, n_es = len(fit["y"]), len(es["y"])
    print(f"Training on {n_fit} rows, early stopping on {n_es} rows ({params['device']}) ...", flush=True)
    t_train = time.time()
    booster = birth_model.train_birth_model(fit["X"], fit["y"], fit["w"], es["X"], es["y"], es["w"],
                                            params, log_every=50)
    booster.feature_names = names           # so the gains and model.json carry the names
    train_seconds = time.time() - t_train
    print(f"Best iteration: {booster.num_boosted_rounds()} trees, in {train_seconds:.0f} s.", flush=True)
    del fit, es                             # the validation days need the memory

    # 3. Validation, one day at a time. Sampling pass: the calibrator's bin edges need raw
    # probabilities before the first pass can sort rows into bins.
    rng = np.random.default_rng(0)
    sample = []
    for day in val_days:
        x = load_table(val_dir / f"{day}.npz")["X"]
        sample.append(birth_model.predict_birth(booster, x[rng.random(len(x)) < EDGE_SAMPLE_FRACTION]))
    sample = np.concatenate(sample)
    if len(sample) < 2:
        raise SystemExit("The validation tables are too small to calibrate on.")
    bins = birth_model.empty_bins(birth_model.quantile_edges(sample, params["calibration_bins"]))

    sums = {key: dict.fromkeys(("n", "births", "sse_clim", "sse_raw", "sse_cal", "days", "raw_wins"), 0.0)
            for key in ["all", *leads_min]}

    def validation_tables():
        """(day's table, its labels as float, its raw probabilities) for each validation day."""
        for day in val_days:
            table = load_table(val_dir / f"{day}.npz")
            yield table, table["y"].astype(float), birth_model.predict_birth(booster, table["X"])

    for table, y, p_raw in validation_tables():             # first pass
        p_clim = climatology.predict(table["block_row"], table["block_col"], hours(table, cfg))
        birth_model.add_to_bins(bins, p_raw, y)
        for key, rows in lead_groups(table["lead_min"], leads_min):
            if not len(y[rows]):
                continue
            s, n = sums[key], len(y[rows])
            brier_clim = metrics.brier(p_clim[rows], y[rows])
            brier_raw = metrics.brier(p_raw[rows], y[rows])
            s["n"] += n
            s["births"] += y[rows].sum()
            s["sse_clim"] += brier_clim * n                 # a sum over rows, so days of any size add up
            s["sse_raw"] += brier_raw * n
            s["days"] += 1
            s["raw_wins"] += brier_raw < brier_clim

    calibrator = Calibrator.fit_streaming(bins)
    for table, y, p_raw in validation_tables():             # second pass
        p_cal = calibrator.predict(p_raw)
        for key, rows in lead_groups(table["lead_min"], leads_min):
            if len(y[rows]):
                sums[key]["sse_cal"] += metrics.brier(p_cal[rows], y[rows]) * len(y[rows])

    # 4. Artifacts and the report.
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    booster.save_model(ARTIFACTS_DIR / "model.json")
    calibrator.to_npz(ARTIFACTS_DIR / "calibration.npz", bins)     # with the bins: the reliability numbers
    climatology.to_npz(ARTIFACTS_DIR / "climatology.npz")
    gain = booster.get_score(importance_type="gain")        # a feature no tree uses is left out
    scores = {"overall": score_row(sums["all"]),
              "by_lead_min": {str(lead): score_row(sums[lead]) for lead in leads_min if sums[lead]["n"]}}
    report = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": git_commit(REPO_ROOT),
        "settings": {"birth_model": params, "archive": cfg["archive"]},
        "feature_names": names,
        "tables": {split: {"git_commit": manifests[split]["git_commit"],
                           "negative_fraction": manifests[split]["rules"]["negative_fraction"]}
                   for split in ("train", "validation")},
        "days": {"fit": len(fit_days), "early_stopping": len(es_days), "validation": len(val_days)},
        "rows": {"fit": n_fit, "early_stopping": n_es, "validation": int(sums["all"]["n"])},
        "best_iteration": booster.num_boosted_rounds(),
        "train_seconds": round(train_seconds, 1),
        "calibration": {"reliability": "raw model, out-of-sample, validation days",
                        "bins": len(bins.count), "points": len(calibrator.x),
                        "edge_sample_rows": len(sample)},
        "feature_importance_gain": {name: gain.get(name, 0.0) for name in names},
        "labels": {"bss_raw_vs_climatology": LABELS["raw"], "brier_calibrated": LABELS["calibrated"],
                   "bss_calibrated_vs_climatology": LABELS["calibrated"]},
        "scores": scores,
    }
    write_json(ARTIFACTS_DIR / "report.json", report)

    print()
    print(f"Validation: {len(val_days)} days. BSS = Brier skill score against the climatology.")
    print(f"  raw: {LABELS['raw']}.   calibrated: {LABELS['calibrated']}.")
    print(f"{'lead':>8s} {'rows':>11s} {'base rate':>10s} {'Brier clim':>11s} {'Brier raw':>11s} "
          f"{'BSS raw':>8s} {'Brier cal':>11s} {'BSS cal':>8s}   raw beats clim")
    table = [("all", scores["overall"])]
    table += [(f"+{lead} min", row) for lead, row in scores["by_lead_min"].items()]
    for name, row in table:
        print(f"{name:>8s} {row['n']:11d} {row['base_rate']:10.4%} {row['brier_climatology']:11.3e} "
              f"{row['brier_raw']:11.3e} {row['bss_raw_vs_climatology']:8.3f} "
              f"{row['brier_calibrated']:11.3e} {row['bss_calibrated_vs_climatology']:8.3f}   "
              f"{row['raw_beats_climatology']}")
    top = sorted(report["feature_importance_gain"].items(), key=lambda item: -item[1])[:5]
    print("Largest gains: " + ", ".join(f"{name} {value:.0f}" for name, value in top))
    print(f"Wrote {ARTIFACTS_DIR} in {(time.time() - t_start) / 60:.1f} min.")


if __name__ == "__main__":
    main()
