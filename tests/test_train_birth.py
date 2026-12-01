"""End-to-end test of scripts/train_birth.py on small hand-made tables; tmp_path stands in for data/."""
import json

import numpy as np
import pytest
import xgboost
from conftest import MODEL_PARAMS, write_tables

from scripts import train_birth
from stormlattice.birth_model import Calibrator, Climatology, predict_birth
from stormlattice.features import FEATURE_NAMES

TRAIN_DAYS, VALIDATION_DAYS = ["20220601", "20220603", "20220605"], ["20250601", "20250603"]


@pytest.fixture
def data(tmp_path, monkeypatch):
    """tmp_path as the data directory, small model settings, and artifacts written under tmp_path."""
    monkeypatch.setenv("STORM_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(train_birth, "model_settings", lambda settings: dict(MODEL_PARAMS))
    monkeypatch.setattr(train_birth, "ARTIFACTS_DIR", tmp_path / "artifacts" / "birth")
    return tmp_path


def test_train_birth_writes_the_artifacts_and_the_report(data, capsys):
    write_tables(data, "train", TRAIN_DAYS, 0.5)
    write_tables(data, "validation", VALIDATION_DAYS, 1.0)
    train_birth.main([])
    out_dir = data / "artifacts" / "birth"
    assert sorted(p.name for p in out_dir.iterdir()) == ["calibration.npz", "climatology.npz", "model.json",
                                                         "report.json"]
    report = json.loads((out_dir / "report.json").read_text())

    assert report["settings"]["birth_model"] == MODEL_PARAMS and report["feature_names"] == FEATURE_NAMES
    assert report["days"] == {"fit": 2, "early_stopping": 1, "validation": 2}
    assert report["rows"]["validation"] == 12000
    assert report["rows"]["fit"] > report["rows"]["early_stopping"] > 0
    assert report["tables"]["train"]["git_commit"] == "commit-of-the-train-tables"
    assert report["tables"]["validation"]["git_commit"] == "commit-of-the-validation-tables"
    assert report["generated_utc"].endswith("Z") and isinstance(report["git_commit"], str)
    assert 1 <= report["best_iteration"] <= 100
    gain = report["feature_importance_gain"]
    assert list(gain) == FEATURE_NAMES and max(gain, key=gain.get) == "max_dbz"     # the planted feature
    assert report["labels"] == {"bss_raw_vs_climatology": "out-of-sample",
                                "brier_calibrated": "in-sample on validation, optimistic",
                                "bss_calibrated_vs_climatology": "in-sample on validation, optimistic"}

    scores = report["scores"]
    assert list(scores["by_lead_min"]) == ["10", "20", "30", "40", "50", "60"]
    for row in [scores["overall"], *scores["by_lead_min"].values()]:
        assert set(row) == {"n", "base_rate", "brier_climatology", "brier_raw", "bss_raw_vs_climatology",
                            "brier_calibrated", "bss_calibrated_vs_climatology", "raw_beats_climatology"}
        assert row["raw_beats_climatology"].endswith("of 2 days")
    overall = scores["overall"]
    assert overall["n"] == 12000 == sum(row["n"] for row in scores["by_lead_min"].values())
    assert 0.08 < overall["base_rate"] < 0.17
    assert overall["bss_raw_vs_climatology"] > 0.1          # the model found max_dbz; the climatology cannot
    assert overall["brier_calibrated"] <= overall["brier_raw"] + 1e-4      # in-sample: it cannot hurt much
    assert overall["raw_beats_climatology"] == "2 of 2 days"

    # the saved pieces load again and give probabilities
    booster = xgboost.Booster(model_file=out_dir / "model.json")
    assert booster.feature_names == FEATURE_NAMES and booster.num_boosted_rounds() == report["best_iteration"]
    p = predict_birth(booster, np.zeros((3, len(FEATURE_NAMES)), dtype=np.float32))
    assert np.all(Calibrator.from_npz(out_dir / "calibration.npz").predict(p) >= 0)
    assert Climatology.from_npz(out_dir / "climatology.npz").rate.shape == (24, 15, 20)
    # the calibrator's bins are saved too: every validation row is in one of them
    assert report["calibration"]["reliability"] == "raw model, out-of-sample, validation days"
    with np.load(out_dir / "calibration.npz") as f:
        assert f["bin_count"].sum() == 12000 and len(f["bin_edges"]) == len(f["bin_count"]) + 1
        assert len(f["bin_mean_raw"]) == len(f["bin_birth_share"]) == report["calibration"]["bins"]
    printed = capsys.readouterr().out
    assert "out-of-sample" in printed and "in-sample on validation, optimistic" in printed


def test_train_birth_refuses_tables_that_do_not_match(data):
    with pytest.raises(SystemExit, match="run scripts/build_tables.py --split train first"):
        train_birth.main([])
    write_tables(data, "train", TRAIN_DAYS, 0.5)
    write_tables(data, "validation", VALIDATION_DAYS, 1.0, features_cfg={"neighbourhood_km": 30})
    with pytest.raises(SystemExit, match="built differently \\(features\\)"):
        train_birth.main([])
    assert not (data / "artifacts").exists()


def test_train_birth_refuses_thinned_validation_tables(data):
    write_tables(data, "train", TRAIN_DAYS, 0.5)
    write_tables(data, "validation", VALIDATION_DAYS, 0.5)
    with pytest.raises(SystemExit, match="calibration needs complete days"):
        train_birth.main([])
