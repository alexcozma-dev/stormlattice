"""Tests for scripts/evaluate.py on small hand-made tables; tmp_path stands in for data/, artifacts/
and the repo that holds config/days.yaml."""
import json
import shutil
import subprocess

import numpy as np
import pytest
import xgboost
import yaml
from conftest import MODEL_PARAMS, exact_capture, write_tables
from sklearn.metrics import roc_auc_score

from scripts import evaluate, train_birth
from stormlattice import metrics
from stormlattice.birth_model import Calibrator, Climatology, predict_birth, target_hour
from stormlattice.features import FEATURE_NAMES

TRAIN_DAYS, VALIDATION_DAYS = ["20220601", "20220603", "20220605"], ["20250601", "20250603"]
TEST_DAYS = ["20260601", "20260604", "20260607"]
RUN = ["--reason", "final evaluation"]


def git(repo, *command):
    """Run git in `repo`, with an author so that a commit works on any machine."""
    subprocess.run(["git", "-c", "user.name=test", "-c", "user.email=test@example.com",
                    "-c", "commit.gpgsign=false", *command], cwd=repo, check=True, capture_output=True)


def write_days(repo, test_days, replay):
    """Write config/days.yaml of the repo under test."""
    (repo / "config" / "days.yaml").write_text(yaml.safe_dump(
        {"train": TRAIN_DAYS, "validation": VALIDATION_DAYS, "test": test_days, "replay": replay}))


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A git repo with a committed config/days.yaml that has one replay day; data/ and artifacts/ beside it.

    Returns (repo, data): data is the data directory, with no tables yet.
    """
    repo, data = tmp_path / "repo", tmp_path / "data"
    (repo / "config").mkdir(parents=True)
    write_days(repo, TEST_DAYS, replay=[TEST_DAYS[0]])
    git(repo, "init", "-q")
    git(repo, "add", "config/days.yaml")
    git(repo, "commit", "-q", "-m", "days")
    monkeypatch.setenv("STORM_DATA_DIR", str(data))
    monkeypatch.setattr(evaluate, "REPO_ROOT", repo)
    monkeypatch.setattr(evaluate, "DAYS_FILE", repo / "config" / "days.yaml")
    monkeypatch.setattr(evaluate, "RESULTS_PATH", repo / "results.md")
    for script in (evaluate, train_birth):
        monkeypatch.setattr(script, "ARTIFACTS_DIR", tmp_path / "artifacts" / "birth")
    monkeypatch.setattr(train_birth, "model_settings", lambda settings: dict(MODEL_PARAMS))
    return repo, data


def test_evaluate_refuses_until_the_replay_days_are_committed(repo):
    repo, data = repo
    with pytest.raises(SystemExit) as no_reason:            # argparse: --reason is required
        evaluate.main([])
    assert no_reason.value.code == 2

    write_days(repo, TEST_DAYS, replay=[])
    git(repo, "commit", "-q", "-am", "no replay days")
    with pytest.raises(SystemExit, match="replay in .* is empty"):
        evaluate.main(RUN)

    write_days(repo, TEST_DAYS, replay=[TEST_DAYS[1]])      # chosen, but only in the work tree
    with pytest.raises(SystemExit, match="uncommitted changes"):
        evaluate.main(RUN)
    git(repo, "add", "config/days.yaml")                    # staged is not committed
    with pytest.raises(SystemExit, match="uncommitted changes"):
        evaluate.main(RUN)

    git(repo, "commit", "-q", "-m", "replay days")
    # past the replay checks: the next thing missing
    with pytest.raises(SystemExit, match="model.json, calibration.npz, climatology.npz, report.json not"):
        evaluate.main(RUN)
    assert not (data / "test_opened.json").exists()         # a refused run opened nothing


def test_evaluate_refuses_tables_that_do_not_match_the_model(repo, tmp_path):
    repo, data = repo
    artifacts = tmp_path / "artifacts" / "birth"
    artifacts.mkdir(parents=True)
    def write_report(feature_names, train_commit="commit-of-the-train-tables"):
        """A stand-in report.json: what the refusals read of it."""
        (artifacts / "report.json").write_text(json.dumps(
            {"feature_names": feature_names, "tables": {"train": {"git_commit": train_commit}}}))

    for name in evaluate.ARTIFACTS:                         # stand-ins: no refusal loads the model
        (artifacts / name).write_text("")
    write_report(FEATURE_NAMES)
    write_tables(data, "train", TRAIN_DAYS, 0.5)

    def refused(match, **table_args):
        """evaluate.main refuses the test tables written with table_args, with a message matching `match`."""
        shutil.rmtree(data / "tables" / "test", ignore_errors=True)
        if table_args:
            write_tables(data, "test", **table_args)
        with pytest.raises(SystemExit, match=match):
            evaluate.main(RUN)

    refused("build_tables.py --split test --final first")                       # no test tables at all
    refused("built differently \\(features\\)", days=TEST_DAYS, negative_fraction=1.0,
            features_cfg={"neighbourhood_km": 30})                              # mismatched rules
    refused("scoring needs complete days", days=TEST_DAYS, negative_fraction=0.5)
    refused("No table for 1 of the 3 test days \\(20260607\\)", days=TEST_DAYS[:2], negative_fraction=1.0)
    write_report(FEATURE_NAMES[:-1])
    refused("features the model was trained with", days=TEST_DAYS, negative_fraction=1.0)
    write_report(FEATURE_NAMES, train_commit="an-earlier-build-of-the-train-tables")
    refused("the model was trained on other train tables; retrain or restore them",
            days=TEST_DAYS, negative_fraction=1.0)
    assert not (data / "test_opened.json").exists() and not (repo / "results.md").exists()
    assert not (artifacts / "test_report.json").exists()


def test_evaluate_scores_the_test_days_and_writes_both_outputs(repo, tmp_path, capsys):
    repo, data = repo
    write_tables(data, "train", TRAIN_DAYS, 0.5)
    write_tables(data, "validation", VALIDATION_DAYS, 1.0)
    write_tables(data, "test", TEST_DAYS, 1.0)
    train_birth.main([])
    capsys.readouterr()
    evaluate.main(RUN)
    printed = capsys.readouterr().out
    artifacts = tmp_path / "artifacts" / "birth"
    report = json.loads((artifacts / "test_report.json").read_text())
    text = (repo / "results.md").read_text()

    assert report["reason"] == "final evaluation" and report["replay_days"] == [TEST_DAYS[0]]
    assert report["days"] == {"scored": 3, "missing": [], "list": TEST_DAYS}
    scores = report["scores"]
    by_lead = scores["by_lead_min"]
    assert list(by_lead) == ["10", "20", "30", "40", "50", "60"]
    for row in [scores["core"], scores["all"], *by_lead.values()]:
        assert row["brier_zero"] == pytest.approx(row["base_rate"])     # (0 - y)^2 = y
        vs_zero = 1 - row["brier_calibrated"] / row["base_rate"]         # the zero forecast as the reference
        assert row["bss_calibrated_vs_zero"] == pytest.approx(vs_zero)
        low, high = row["bss_calibrated_vs_climatology_interval95"]
        assert low <= row["bss_calibrated_vs_climatology"] <= high
        assert row["calibrated_beats_climatology"].endswith("of 3 days")
    assert scores["all"]["n"] == 18000 == sum(row["n"] for row in by_lead.values())
    assert scores["core"]["n"] == sum(by_lead[lead]["n"] for lead in ("30", "40", "50", "60"))
    assert scores["core"]["bss_calibrated_vs_climatology"] > 0.1        # the model found max_dbz
    assert scores["core"]["calibrated_beats_climatology"] == "3 of 3 days"

    # The "all" row again, from the files, with every row in memory at once.
    booster = xgboost.Booster(model_file=artifacts / "model.json")
    tables = [dict(np.load(data / "tables" / "test" / f"{day}.npz")) for day in TEST_DAYS]
    y, t0_slot, lead_min, block_row, block_col = (
        np.concatenate([table[name] for table in tables])
        for name in ("y", "t0_slot", "lead_min", "block_row", "block_col"))
    p_raw = predict_birth(booster, np.concatenate([table["X"] for table in tables]))
    p_cal = Calibrator.from_npz(artifacts / "calibration.npz").predict(p_raw)
    p_clim = Climatology.from_npz(artifacts / "climatology.npz").predict(
        block_row, block_col, target_hour(t0_slot, lead_min, start_hour_utc=10, cadence_min=10))
    assert scores["all"]["base_rate"] == pytest.approx(y.mean())
    assert scores["all"]["brier_raw"] == pytest.approx(metrics.brier(p_raw, y))
    assert scores["all"]["brier_calibrated"] == pytest.approx(metrics.brier(p_cal, y))
    assert scores["all"]["brier_climatology"] == pytest.approx(metrics.brier(p_clim, y))
    assert scores["all"]["bss_calibrated_vs_climatology"] == pytest.approx(
        metrics.brier_skill(p_cal, p_clim, y))
    assert scores["all"]["bss_raw_vs_climatology"] == pytest.approx(metrics.brier_skill(p_raw, p_clim, y))
    core = (lead_min >= 30) & (lead_min <= 60)
    assert scores["core"]["bss_calibrated_vs_climatology"] == pytest.approx(
        metrics.brier_skill(p_cal[core], p_clim[core], y[core]))
    first_day = report["by_day"][TEST_DAYS[0]]["all"]
    assert first_day["n"] == 6000
    assert first_day["brier_calibrated"] == pytest.approx(metrics.brier(p_cal[:6000], y[:6000]))

    # Ranking scores, counted from bins a day at a time, against sklearn and a full sort of every row.
    # p_clim is random here (hand-made blocks and hours), so the climatology has no skill.
    assert report["headline"] == "scores.core.capture_top1_calibrated" and report["split"] == "test"
    for row, rows in ((scores["all"], slice(None)), (scores["core"], core), (by_lead["10"], lead_min == 10)):
        assert row["births"] == y[rows].sum()
        for name, p in (("calibrated", p_cal), ("climatology", p_clim)):
            assert row[f"auc_{name}"] == pytest.approx(roc_auc_score(y[rows], p[rows]), abs=0.002)
            for top, fraction in (("top1", 0.01), ("top5", 0.05)):
                share = row[f"capture_{top}_{name}"]
                assert share == pytest.approx(exact_capture(p[rows], y[rows], fraction), abs=0.002)
                assert row[f"lift_{top}_{name}"] == pytest.approx(share / fraction)
        assert row["auc_calibrated"] > 0.8 and 0.4 < row["auc_climatology"] < 0.6
        assert row["capture_top5_calibrated"] > 3 * 0.05 > row["capture_top5_climatology"]
    # The headline's interval, and what it was counted from: each day's births above the boundary.
    low, high = scores["core"]["capture_top1_calibrated_interval95"]
    assert low <= scores["core"]["capture_top1_calibrated"] <= high
    assert "capture_top1_calibrated_interval95" not in scores["all"]
    by_day = [report["by_day"][day]["core"] for day in TEST_DAYS]
    assert sum(d["births"] for d in by_day) == scores["core"]["births"]
    assert sum(d["births_in_top1_calibrated"] for d in by_day) / scores["core"]["births"] == pytest.approx(
        scores["core"]["capture_top1_calibrated"])

    # reliability of the calibrated model: every row is in one bin
    reliability = report["reliability"]
    assert sum(reliability["count"]) == 18000 and 2 <= len(reliability["count"]) <= 20
    assert len(reliability["mean_predicted"]) == len(reliability["observed_share"]) == len(
        reliability["count"])
    assert reliability["mean_predicted"] == sorted(reliability["mean_predicted"])
    weighted = np.dot(reliability["observed_share"], reliability["count"]) / 18000
    assert weighted == pytest.approx(y.mean())                          # the bins hold every birth

    # docs/results.md leads with the headline sentence; then the two tables, the core group first in
    # each; every number is labelled; the same text is printed
    assert text in printed
    c = scores["core"]
    bss_low, bss_high = c["bss_calibrated_vs_climatology_interval95"]
    assert text.splitlines()[2] == (
        "**At 30-60 min on 3 held-out test days, the 1% of blocks the birth model ranks highest held "
        f"{c['capture_top1_calibrated']:.1%} (95% {100 * low:.1f}-{100 * high:.1f}) of new storms; "
        f"climatology's top 1% held {c['capture_top1_climatology']:.1%}.** "
        f"ROC AUC: model {c['auc_calibrated']:.3f}, climatology {c['auc_climatology']:.3f}. "
        f"Brier skill vs climatology: {c['bss_calibrated_vs_climatology']:.3f} "
        f"({bss_low:.3f}-{bss_high:.3f}) "
        f"(small by nature for events this rare: about {10000 * c['base_rate']:.0f} in 10,000 rows).")
    assert text.count("3 test days, held out") == 3            # the "written by" line and both tables
    assert "chosen before scoring, by the rule written above `replay:` in `config/days.yaml`" in text
    table = [line for line in text.splitlines() if line.startswith("|")]
    names = ["core: leads 30-60 min", "+10 min", "+20 min", "+30 min", "+40 min", "+50 min", "+60 min",
             "all leads"]
    assert [line.split("|")[1].strip() for line in table] == ["Leads", "---", *names, "Leads", "---", *names]
    assert "ROC AUC, model" in table[0] and "Births in the model's top 1% of rows (lift)" in table[0]
    assert f"{c['capture_top1_calibrated']:.1%} ({c['lift_top1_calibrated']:.1f}x)" in table[2]
    assert "BSS, calibrated vs climatology" in table[10] and "Brier, zero" in table[10]

    opened = json.loads((data / "test_opened.json").read_text())
    assert len(opened) == 1 and opened[0]["script"] == "scripts/evaluate.py"
    assert opened[0]["reason"] == "final evaluation" and opened[0]["argv"] == RUN

    # A test day without a table: refused, or scored with --allow-missing-days and said so.
    write_days(repo, [*TEST_DAYS, "20260610"], replay=[TEST_DAYS[0]])
    git(repo, "commit", "-q", "-am", "one more test day")
    with pytest.raises(SystemExit, match="No table for 1 of the 4 test days \\(20260610\\)"):
        evaluate.main(RUN)
    evaluate.main(RUN + ["--allow-missing-days"])
    text = (repo / "results.md").read_text()
    assert "3 of the 4 test days, held out (no table for 20260610)" in text
    assert text.splitlines()[2].startswith("**At 30-60 min on 3 of the 4 held-out test days, the 1% of ")
    assert json.loads((artifacts / "test_report.json").read_text())["days"]["missing"] == ["20260610"]
    assert len(json.loads((data / "test_opened.json").read_text())) == 2    # every scoring run is on record


def test_validation_split_gives_the_same_scores_and_opens_nothing(repo, tmp_path, capsys):
    repo, data = repo
    write_tables(data, "train", TRAIN_DAYS, 0.5)
    write_tables(data, "validation", VALIDATION_DAYS, 1.0)
    train_birth.main([])
    # No replay days, days.yaml not committed, no test tables, no --reason: none of that is asked for.
    write_days(repo, TEST_DAYS, replay=[])
    capsys.readouterr()
    evaluate.main(["--split", "validation"])
    printed = capsys.readouterr().out
    artifacts = tmp_path / "artifacts" / "birth"
    assert sorted(p.name for p in artifacts.iterdir()) == [
        "calibration.npz", "climatology.npz", "model.json", "report.json", "validation_scores.json"]
    assert not (repo / "results.md").exists() and not (data / "test_opened.json").exists()

    report = json.loads((artifacts / "validation_scores.json").read_text())
    assert report["split"] == "validation" and "replay_days" not in report
    assert report["days"] == {"scored": 2, "missing": [], "list": VALIDATION_DAYS}
    assert report["headline"] == "scores.core.capture_top1_calibrated"
    core = report["scores"]["core"]
    assert core["auc_calibrated"] > 0.8 and core["capture_top5_calibrated"] > 3 * 0.05
    low, high = core["capture_top1_calibrated_interval95"]
    assert low <= core["capture_top1_calibrated"] <= high
    assert report["scores"]["all"]["n"] == 12000 and list(report["scores"]["by_lead_min"]) == [
        "10", "20", "30", "40", "50", "60"]
    # the Brier scores are those of train_birth's own validation report
    trained = json.loads((artifacts / "report.json").read_text())["scores"]["overall"]
    assert report["scores"]["all"]["brier_calibrated"] == pytest.approx(trained["brier_calibrated"])
    assert report["scores"]["all"]["brier_climatology"] == pytest.approx(trained["brier_climatology"])
    # printed, and plainly not the test result
    assert "**At 30-60 min on 2 validation days, the 1% of blocks the birth model ranks highest" in printed
    assert "in-sample and optimistic. This is not the test result." in printed
    assert "Replay days" not in printed and "held-out" not in printed

    # the test days still need their reason and their replay days
    with pytest.raises(SystemExit) as no_reason:
        evaluate.main([])
    assert no_reason.value.code == 2
    with pytest.raises(SystemExit, match="replay in .* is empty"):
        evaluate.main(RUN)
