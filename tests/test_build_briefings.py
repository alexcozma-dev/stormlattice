"""Tests for scripts/build_briefings.py on a hand-made replay folder; no radar, no model, no network."""
import json
import shutil
from datetime import datetime, timedelta, timezone

import pytest

from scripts import build_briefings
from stormlattice.llm import client

DAY = "20220601"                # a real train day name


def forecast_card(issue, risk=0.41, level="red", births=None):
    """A forecast route card as scripts/build_replay.py writes it, with the fields the facts read."""
    risks = [risk, 0.12, 0.25, 0.12, 0.3]
    levels = [level, "amber", "amber", "amber", "amber"]
    return {
        "method": "advection+births", "issue_time_utc": issue.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "risk": risk, "level": level, "members": 200, "buffer_km": 20, "storm_threshold_dbz": 35,
        "storm_cells_near_route": 7,
        "departures": [{"offset_min": 10 * i, "risk": risks[i], "level": levels[i],
                        "depart_utc": (issue + timedelta(minutes=10 * i)).strftime("%Y-%m-%dT%H:%M:%SZ")}
                       for i in range(5)],
        "births_near_route": births if births is not None else [
            {"block_row": 36, "block_col": 71, "p": 0.0321, "lead_min": 30, "km_to_route": 4.1},
            {"block_row": 35, "block_col": 72, "p": 0.004, "lead_min": 60, "km_to_route": 0.0}],
    }


def at(hhmm, second=38):
    return datetime.strptime(f"{DAY} {hhmm}", "%Y%m%d %H:%M").replace(second=second, tzinfo=timezone.utc)


def test_slots_are_the_half_hours_from_1600_to_2330():
    wanted = [hhmm for hhmm in ("15:30", "15:50", "16:00", "16:10", "16:30", "23:00", "23:30", "23:40")
              if build_briefings.wants_briefing(at(hhmm), cadence_min=10)]
    assert wanted == ["16:00", "16:30", "23:00", "23:30"]
    # a frame belongs to the nearest 10-minute mark, also when it was taken just before it
    assert build_briefings.wants_briefing(at("15:58", second=40), 10)           # the 16:00 slot
    assert not build_briefings.wants_briefing(at("23:58", second=40), 10)       # the 00:00 slot
    assert not build_briefings.wants_briefing(at("00:00") + timedelta(days=1), 10)
    assert build_briefings.slot_mark(at("15:58", second=40), 10) == at("16:00", second=0)


def test_chance_text_keeps_two_significant_digits():
    chances = (1.0, 0.9139, 0.123, 0.0321, 0.0031, 0.00012, 0.00002)
    assert [build_briefings.chance_text(p) for p in chances] == [
        "100%", "91%", "12%", "3.2%", "0.31%", "0.012%", "under 0.01%"]


def test_briefing_facts_by_hand():
    model = {"trained_commit": "abc", "validation_bss_raw": 0.1, "test_capture1_core": 0.2018,
             "test_capture1_clim": 0.0241, "capture1_interval95": [0.18, 0.225], "test_auc_core": 0.884,
             "test_bss_core": 0.00214, "interval95": [0.0011, 0.0029], "test_days": 31}
    facts = build_briefings.briefing_facts(forecast_card(at("18:00")), "2022-06-01T18:00:38Z", model)
    assert facts == {
        # 12% at +10 and at +30: the earlier one is named
        "ROUTE-1800": "Route risk for leaving at 18:00 UTC is 41% (red): the share of 200 ensemble members "
                      "in which the flight comes within 20 km of a storm. The lowest-risk departure in the "
                      "next 40 min is 18:10 UTC at 12% (amber).",
        "MRMS-1800": "Radar frame 18:00:38 UTC. 7 storm cells lie within 20 km of the route "
                     "(a storm cell is 35 dBZ or more).",
        "BIRTH-1800": "Highest chances that a new storm forms in a block within 20 km of the route: "
                      "3.2% at +30 min, 4.1 km from the route; 0.4% at +60 min, 0.0 km from the route.",
        "MODEL-TEST": "On 31 held-out days the top 1% of blocks flagged by the birth model held 20.2% of "
                      "new storms at 30-60 min (climatology: 2.4%). Its Brier skill score against "
                      "climatology was 0.002 (95% interval 0.001 to 0.003).",
    }
    # no test scores yet: no MODEL-TEST; no blocks near the route: said in words
    quiet = forecast_card(at("18:00"), births=[])
    quiet["storm_cells_near_route"] = 0
    facts = build_briefings.briefing_facts(quiet, "2022-06-01T18:00:38Z", {"trained_commit": "abc"})
    assert list(facts) == ["ROUTE-1800", "MRMS-1800", "BIRTH-1800"]
    assert facts["MRMS-1800"].startswith("Radar frame 18:00:38 UTC. No storm cell lies within 20 km")
    assert facts["BIRTH-1800"] == "No block within 20 km of the route has a birth forecast."
    assert list(build_briefings.briefing_facts(quiet, "2022-06-01T18:00:38Z", None)) == list(facts)


@pytest.fixture
def replay(tmp_path, monkeypatch):
    """A replay folder for DAY: slots every 10 minutes from 15:50 to 00:10 UTC, and no API key anywhere.

    Every slot has a forecast card, except 17:00 (persistence) and 18:30 (a forecast that is unavailable).
    """
    monkeypatch.setattr(build_briefings, "REPLAY_DIR", tmp_path)
    monkeypatch.setenv("STORM_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    for name in ("GEMINI_API_KEY", "OPENROUTER_API_KEY", "LLM_FALLBACK_PROVIDER", "LLM_MODEL"):
        monkeypatch.delenv(name, raising=False)
    slept = []
    monkeypatch.setattr(build_briefings.time, "sleep", slept.append)
    out = tmp_path / DAY
    out.mkdir()
    frames = []
    for i in range(51):
        t = at("15:50") + timedelta(minutes=10 * i)
        card = forecast_card(t)
        if f"{t:%H%M}" == "1700":
            card = {"method": "persistence", "level": "observed", "storms_near_route": True}
        if f"{t:%H%M}" == "1830":
            card.update({"risk": None, "level": "unavailable"})
        (out / f"route_{t:%H%M}.json").write_text(json.dumps(card))
        frames.append({"time_utc": t.strftime("%Y-%m-%dT%H:%M:%SZ"), "obs": None,
                       "route": f"route_{t:%H%M}.json"})
    (out / "index.json").write_text(json.dumps(
        {"day": DAY, "frames": frames, "model": {"trained_commit": "abc"}}))
    return out, slept


EXPECTED = [f"briefing_{hour}{minute}.json" for hour in range(16, 24) for minute in ("00", "30")
            if f"{hour}{minute}" not in ("1700", "1830")]


def test_main_writes_a_briefing_for_each_half_hour_slot_with_a_forecast(replay, capsys):
    out, slept = replay
    build_briefings.main([DAY])
    assert sorted(p.name for p in out.glob("briefing_*")) == EXPECTED and len(EXPECTED) == 14
    index = json.loads((out / "index.json").read_text())
    assert [b["file"] for b in index["briefings"]] == EXPECTED          # in time order
    assert index["briefings"][0] == {"time_utc": "2022-06-01T16:00:38Z", "file": "briefing_1600.json"}
    assert index["day"] == DAY and len(index["frames"]) == 51           # the rest of index.json is kept

    briefing = json.loads((out / "briefing_1800.json").read_text())
    assert set(briefing) == {"time_utc", "text", "source", "provider", "model", "generated_utc", "reason",
                             "facts"}
    assert briefing["time_utc"] == "2022-06-01T18:00:38Z"
    # no key: the template, which cites every fact id
    assert briefing["source"] == "template" and briefing["reason"] == "no API key"
    assert list(briefing["facts"]) == ["ROUTE-1800", "MRMS-1800", "BIRTH-1800"]
    assert all(f"[{fact_id}]" in briefing["text"] for fact_id in briefing["facts"])
    assert slept == []                                                  # nothing was sent, so no waiting
    assert "14 briefings" in capsys.readouterr().out
    assert not (out.parent / "data" / "test_opened.json").exists()      # a train day opens nothing


def test_main_waits_between_slots_that_went_to_the_provider(replay, monkeypatch):
    out, slept = replay
    asked = []

    def fake_brief(facts, llm):
        asked.append(list(facts))
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        if len(asked) == 3:         # one answer from the cache: written long before this run
            now = "2022-01-01T00:00:00Z"
        return {"text": "Risk is 41% [ROUTE].", "source": "llm", "provider": "gemini", "model": "gemini-test",
                "generated_utc": now, "reason": None}

    monkeypatch.setattr(client, "brief", fake_brief)
    build_briefings.main([DAY])
    assert len(asked) == 14 and asked[0][0] == "ROUTE-1600"
    assert slept == [5.0] * 12          # 13 gaps, and none after the answer that came from the cache
    briefing = json.loads((out / "briefing_1600.json").read_text())
    assert (briefing["source"], briefing["provider"], briefing["model"]) == ("llm", "gemini", "gemini-test")


def test_main_refuses_held_out_days_and_a_day_without_a_replay(replay):
    out, _ = replay
    opened = out.parent / "data" / "test_opened.json"
    with pytest.raises(SystemExit, match="20260601 is a test day"):
        build_briefings.main(["20260601"])
    with pytest.raises(SystemExit, match="run scripts/build_replay.py 20220603 first"):
        build_briefings.main(["20220603"])
    with pytest.raises(SystemExit, match="run scripts/build_replay.py 20260601 first"):
        build_briefings.main(["20260601", "--allow-test-day"])         # allowed, but there is no replay
    assert list(out.glob("briefing_*")) == [] and not opened.exists()   # a refused run leaves no record


def test_briefings_for_a_held_out_day_are_recorded(replay):
    out, _ = replay
    shutil.copytree(out, out.parent / "20260601")                       # the same replay, as a test day
    build_briefings.main(["20260601", "--allow-test-day"])
    assert len(list((out.parent / "20260601").glob("briefing_*"))) == 14
    opened = json.loads((out.parent / "data" / "test_opened.json").read_text())
    assert len(opened) == 1 and set(opened[0]) == {"utc", "git_commit", "script", "argv", "reason"}
    assert opened[0]["script"] == "scripts/build_briefings.py"
    assert opened[0]["argv"] == ["20260601", "--allow-test-day"]
    assert opened[0]["reason"] == "briefings for a held-out day: forecast facts are sent to the LLM provider"
