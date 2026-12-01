"""Write the briefings of one replay day ahead of time: one per half hour of the afternoon.

    python scripts/build_briefings.py 20220601
    python scripts/build_briefings.py 20260716 --allow-test-day

Run it after scripts/build_replay.py. It reads only the replay folder (index.json and the route
cards), never the radar, and writes

    web/replay/<YYYYMMDD>/briefing_<HHMM>.json   one per chosen slot, named like its route card:
        time_utc        the radar frame the briefing is about
        text            the briefing
        source          "llm" or "template"
        provider, model, generated_utc   who wrote the text and when (the LLM answer that was
                        used, also when it came from the cache); provider and model are null
                        for a template
        reason          why it is a template; null for an LLM text
        facts           the facts the text was written from: source id -> sentence
    index.json          gains "briefings": [{"time_utc", "file"}], in time order

The page shows these files. It never calls the LLM.

Which slots: the 10-minute slots at :00 and :30 from 16:00 to 23:30 UTC (the Florida afternoon),
if the slot's route card is a forecast with a risk. A slot with a persistence card or an
unavailable one gets no briefing.

The facts are computed in code and are the only thing the LLM sees. Each id is what a sentence cites:
    ROUTE-<HHMM>    the risk and level for leaving now, and the lowest-risk departure in the window
    MRMS-<HHMM>     the radar frame's time and the storm cells within the buffer of the route now
    BIRTH-<HHMM>    the blocks near the route where a new storm is most likely (births_near_route)
    MODEL-TEST      the birth model's test result, as the page's header line gives it (the share
                    of new storms in the model's top 1% of blocks, and the climatology's), plus
                    its Brier skill; only if index.json has it, that is, if
                    artifacts/birth/test_report.json existed when the replay was built

llm.client.brief writes the text: the LLM's draft if it passes the guardrail (no number that is
not in the facts; one regeneration), otherwise the template, with the reason. With no API key
every briefing is a template. Answers are cached by their input in data/llm/, so a second run with
the same route cards sends nothing. The script waits 5 s after a slot that went to the provider.

Test days: the same refusal as build_replay.py. A day in the test or replay list of
config/days.yaml needs --allow-test-day. Such a run adds a record to data/test_opened.json
(jobs.log_test_opening): the facts of a held-out day go to the LLM provider, and that is on record.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

from stormlattice import route
from stormlattice.config import data_dir, settings
from stormlattice.jobs import git_commit, log_test_opening
from stormlattice.llm import client

REPO_ROOT = Path(__file__).resolve().parents[1]
DAYS_FILE = REPO_ROOT / "config" / "days.yaml"
REPLAY_DIR = REPO_ROOT / "web" / "replay"
HELD_OUT = ("test", "replay")       # lists in days.yaml that must not be looked at early

FIRST_HHMM, LAST_HHMM = (16, 0), (23, 30)   # slots from 16:00 to 23:30 UTC
MINUTES = (0, 30)                           # at :00 and :30
PAUSE_S = 5.0                               # between slots that went to the provider
CORE_LEADS_TEXT = "30-60 min"               # the leads of the test score (scripts/evaluate.py, core group)
OPENING_REASON = "briefings for a held-out day: forecast facts are sent to the LLM provider"


def split_of(day: str) -> str | None:
    """The list in config/days.yaml that holds `day`, or None if no list does."""
    days = yaml.safe_load(DAYS_FILE.read_text())
    for split, members in days.items():
        if day in (members or []):
            return split
    return None


def parse_utc(text: str) -> datetime:
    """A time as index.json writes it, e.g. 2022-06-01T18:00:38Z, as a UTC datetime."""
    return datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)


def slot_mark(t: datetime, cadence_min: int) -> datetime:
    """The 10-minute mark of the slot a frame belongs to: the mark nearest to the frame's own time.

    A frame sits within a few minutes of its mark (archive.max_frame_offset_min), before or after.
    """
    step_s = cadence_min * 60
    return datetime.fromtimestamp(round(t.timestamp() / step_s) * step_s, tz=timezone.utc)


def wants_briefing(t: datetime, cadence_min: int) -> bool:
    """Whether the slot of a frame at time t is one of the half-hour slots from 16:00 to 23:30 UTC."""
    mark = slot_mark(t, cadence_min)
    return mark.minute in MINUTES and FIRST_HHMM <= (mark.hour, mark.minute) <= LAST_HHMM


def is_forecast(card: dict) -> bool:
    """Whether a route card is a forecast with a risk for leaving now."""
    return card.get("method") in route.FORECAST_METHODS and card.get("risk") is not None


def chance_text(p: float) -> str:
    """A probability as text with two significant digits: 12%, 3.2%, 0.31%; "under 0.01%" below that."""
    percent = 100 * p
    if percent < 0.01:
        return "under 0.01%"
    return f"{percent:.0f}%" if percent >= 10 else f"{percent:.2g}%"


def briefing_facts(card: dict, time_utc: str, model: dict | None) -> dict:
    """The facts for one briefing: source id -> one or two sentences, numbers already formatted.

    card: a forecast route card (route_<HHMM>.json). time_utc: its frame's time from index.json.
    model: index.json's "model", or None. The ids end in the frame's HHMM, like the route file.
    """
    t = parse_utc(time_utc)
    hhmm, buffer_km = f"{t:%H%M}", card["buffer_km"]
    known = [d for d in card["departures"] if d["risk"] is not None]
    best = min(known, key=lambda d: (d["risk"], d["offset_min"]))       # the earliest of equal risks
    facts = {
        f"ROUTE-{hhmm}": (
            f"Route risk for leaving at {t:%H:%M} UTC is {card['risk']:.0%} ({card['level']}): the share of "
            f"{card['members']} ensemble members in which the flight comes within {buffer_km} km of a storm. "
            f"The lowest-risk departure in the next {card['departures'][-1]['offset_min']} min is "
            f"{parse_utc(best['depart_utc']):%H:%M} UTC at {best['risk']:.0%} ({best['level']})."),
    }

    n = card["storm_cells_near_route"]
    cells = {0: "No storm cell lies", 1: "1 storm cell lies"}.get(n, f"{n} storm cells lie")
    facts[f"MRMS-{hhmm}"] = (f"Radar frame {t:%H:%M:%S} UTC. {cells} within {buffer_km} km of the route "
                             f"(a storm cell is {card['storm_threshold_dbz']} dBZ or more).")

    births = card["births_near_route"]
    if births:
        listed = "; ".join(f"{chance_text(b['p'])} at +{b['lead_min']} min, {b['km_to_route']} km from the "
                           "route" for b in births)
        facts[f"BIRTH-{hhmm}"] = (f"Highest chances that a new storm forms in a block within {buffer_km} km "
                                  f"of the route: {listed}.")
    else:
        facts[f"BIRTH-{hhmm}"] = f"No block within {buffer_km} km of the route has a birth forecast."

    if model and model.get("test_capture1_core") is not None:
        low, high = model.get("interval95") or (None, None)
        interval = f" (95% interval {low:.3f} to {high:.3f})" if low is not None and high is not None else ""
        # The first sentence is the page's header line (web/index.html, showModel).
        facts["MODEL-TEST"] = (f"On {model['test_days']} held-out days the top 1% of blocks flagged by the "
                               f"birth model held {model['test_capture1_core']:.1%} of new storms at "
                               f"{CORE_LEADS_TEXT} (climatology: {model['test_capture1_clim']:.1%}). Its "
                               f"Brier skill score against climatology was {model['test_bss_core']:.3f}"
                               f"{interval}.")
    return facts


def went_to_provider(briefing: dict, started_utc: str) -> bool:
    """Whether client.brief sent a request for this briefing; started_utc is the time just before the call.

    An LLM text whose record is older than the call came from the cache. A template for want of
    a key sent nothing. Any other template followed a request, or two cached drafts that failed
    the guardrail, which this cannot tell apart: it then says True.
    """
    if briefing["source"] == "llm":
        return (briefing["generated_utc"] or "") >= started_utc
    return briefing["reason"] != client.NO_KEY_REASON


def main(argv=None):
    parser = argparse.ArgumentParser(description="Write the briefings of web/replay/<day>/ ahead of time")
    parser.add_argument("day", help="storm day, YYYYMMDD (UTC start date)")
    parser.add_argument("--allow-test-day", action="store_true",
                        help="a day from the test or replay list (only once test days may be looked at)")
    parser.add_argument("--pause", type=float, default=PAUSE_S,
                        help=f"seconds to wait after a slot that went to the provider (default {PAUSE_S:g}; "
                             "the Gemini free tier allows 5 requests a minute, so use 25 there)")
    args = parser.parse_args(argv)
    day = args.day
    datetime.strptime(day, "%Y%m%d")    # raises ValueError on a day that is not YYYYMMDD

    split = split_of(day)
    if split in HELD_OUT and not args.allow_test_day:
        raise SystemExit(f"{day} is a {split} day. Test days are not looked at before the final run; "
                         "pass --allow-test-day when that time has come.")
    out_dir = REPLAY_DIR / day
    index_path = out_dir / "index.json"
    if not index_path.exists():
        raise SystemExit(f"{index_path} not found: run scripts/build_replay.py {day} first")
    if split in HELD_OUT:
        # Past every refusal: this run does send facts of a held-out day to the provider.
        log_test_opening(data_dir() / "test_opened.json", "scripts/build_briefings.py",
                         sys.argv[1:] if argv is None else argv, OPENING_REASON, git_commit(REPO_ROOT))
    index = json.loads(index_path.read_text())
    cadence_min = settings()["archive"]["cadence_min"]

    todo = []           # (frame of index.json, its route card)
    for frame in index["frames"]:
        if wants_briefing(parse_utc(frame["time_utc"]), cadence_min):
            card = json.loads((out_dir / frame["route"]).read_text())
            if is_forecast(card):
                todo.append((frame, card))

    llm = client.load_config()
    listed, reasons, pause = [], [], False
    for n, (frame, card) in enumerate(todo, start=1):
        if pause:
            time.sleep(args.pause)
        started_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        facts = briefing_facts(card, frame["time_utc"], index.get("model"))
        briefing = client.brief(facts, llm)
        pause = went_to_provider(briefing, started_utc)
        name = f"briefing_{parse_utc(frame['time_utc']):%H%M}.json"
        (out_dir / name).write_text(json.dumps({"time_utc": frame["time_utc"], **briefing, "facts": facts},
                                               indent=1) + "\n")
        listed.append({"time_utc": frame["time_utc"], "file": name})
        if briefing["source"] == "template":
            reasons.append(briefing["reason"])
        who = (f"{briefing['provider']} ({briefing['model']})" if briefing["source"] == "llm"
               else f"template: {briefing['reason']}")
        print(f"[{n}/{len(todo)}] {name}  {who}", flush=True)

    index["briefings"] = listed
    index_path.write_text(json.dumps(index, indent=1) + "\n")
    print(f"{day} ({split or 'not in days.yaml'}): {len(listed)} briefings in {out_dir}, "
          f"{len(listed) - len(reasons)} written by the LLM, {len(reasons)} from the template"
          + (f" ({', '.join(sorted(set(reasons)))})" if reasons else ""))
    if not todo:
        print("No slot from 16:00 to 23:30 UTC has a forecast route card: the page keeps its placeholder.")


if __name__ == "__main__":
    main()
