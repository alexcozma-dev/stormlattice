# StormLattice

**Where will a new thunderstorm form along an air-taxi route in the next hour?**

StormLattice forecasts the storms Florida radar cannot see yet. Physics moves the storms that
already exist; a trained model predicts where new ones will form; 200 simulated futures turn
both into a storm risk for a drone or eVTOL route, for leaving now and for every departure in the
next 40 minutes. A language model writes a short briefing from those numbers. **A human operator
makes the go / wait call.**

Built for the Florida Poly AI Hackathon 2026, "Cleared for Takeoff: AI for Florida's Skies".

> **Prototype.** Not for operational flight decisions. The live page replays recorded radar.

- **Live demo:** https://storm.alexcozma.dev (pick a storm day in the header, drag the time slider)
- **Test results:** [`docs/results.md`](docs/results.md)
- **Design and decision log:** [`docs/design.md`](docs/design.md)

---

## Results

Scored **once**, on 31 summer days of 2026 that no part of the model was fitted or tuned on, with
the headline metric fixed before the test days were opened:

| 30-60 min ahead | StormLattice | Climatology |
| --- | ---: | ---: |
| New storms in the top 1% of blocks | **16.7%** (95%: 14.0-19.7) | 3.1% |
| New storms in the top 5% of blocks | 42.3% | 12.2% |
| ROC AUC | 0.881 | 0.622 |

- Climatology = how often storms form in that 8 km block at that UTC hour, from the training years.
- Intervals resample whole days (1,000 resamples). The calibrated model has a lower Brier score
  than climatology on 30 of 31 days. Brier skill is positive but small (0.002), as it must be for
  events this rare: a birth happens in about 4 of 10,000 block-windows, so ranking is the useful
  measure.
- Validation (46 days of 2025) gave 14.9% (12.6-17.4) vs 2.9%; test agrees.

Full tables by lead time: [`docs/results.md`](docs/results.md).

## How it works

| Step | What it does | Code | Status |
| --- | --- | --- | --- |
| Radar | NOAA MRMS composite reflectivity every 10 min, cropped to Florida, 0.02° cells (about 2 km) | `mrms.py`, `archive.py`, `grid.py` | built |
| Physics | Lucas-Kanade optical flow (pysteps) gives the motion; storms are carried along it | `advection.py` | built |
| Labels | A "birth" = a new storm (≥ 35 dBZ) in a quiet 0.08° block (about 8 km) that advection did not bring there | `labels.py`, `storms.py` | built |
| **ML** | XGBoost on 16 features (radar near the block, geography, time, lead), isotonic calibration: the chance of a birth per block, 10-60 min ahead | `features.py`, `birth_model.py` | built |
| Scoring | Model vs climatology on held-out days, day bootstrap | `metrics.py`, `scripts/evaluate.py` | built |
| Ensemble | 200 futures: moved storms plus random births drawn from the model | `nowcast.py` | built |
| Route risk | Share of futures in which the flight passes within 20 km of a storm; departure window | `route.py` | built |
| **LLM** | A short briefing from facts the code computed; every sentence cites a fact; numbers checked | `llm/` | built |
| App | Static map page from replay files; FastAPI for `/health` | `web/`, `api/app.py`, `scripts/build_replay.py` | built |
| Storm deaths | Existing storms shrink and die (survival table, lattice v1) | `survival.py`, `lattice.py` | **not built** (stubs) |
| More baselines | Persistence and probabilistic advection rows in the scoring table | `baselines.py` | **not built** (stub) |
| NOTAMs | LLM reads NOTAM free text | — | **not built** (sandbox API access only) |

The model was trained on 138 summer days (Jun-Aug 2022-24; 111 to fit, 27 to stop early, 444 trees),
calibrated on 46 days of 2025, and tested on 31 days of 2026. Whole summers are kept apart, so no
storm system appears in two splits.

### Where the LLM fits, and where it doesn't

- It **writes** the briefing (google/gemini-3.8-flash via OpenRouter) from a list of facts the code
  computed: radar time, storms near the route, route risk, likeliest new-storm blocks, test scores.
- It **never computes a number and never makes the go/wait call.** A briefing with a number that
  is not in its facts is regenerated once, then replaced by a labelled template written by code.
  Answers must fit a strict schema (pydantic, no extra fields).
- Briefings are **generated ahead of time and cached** for the replay days (16:00-23:30 UTC, every
  30 min); the page never calls an LLM. Each briefing is labelled with its radar frame and its
  model, and is hidden once it is more than 20 minutes older than the frame on screen.

## Limits

- **Storm scale only:** a 2 km radar grid, not wind shear, turbulence or icing.
- **Storms never decay** in the ensemble, and a born storm stays put, so risk leans high for later
  departures. The route card says so.
- **The model mostly uses radar near the block** (about 82% of its splitting gain); geography and
  time of day are under 10%. It learned that new storms form near large existing storms, not where
  the sea breeze will fire before any storm shows. That is the future-work item below.
- **Green / amber / red thresholds (10% / 30%) are placeholders**, labelled as such; an operator
  would set them.
- **Hyperparameters were not tuned:** XGBoost defaults (γ = 0, λ = 1) plus fixed depth 4, learning
  rate 0.05, min_child_weight 100.
- **About 1 in 12 first LLM answers fail the schema**; they are regenerated, and a failure shows as
  a labelled template.
- **Summer convection only** (June-August). Not tested on hurricanes or winter fronts.
- **Replay, not live.** Three test days are on the page; the live radar feed is future work.
- Boundary-based storm nowcasting is not new (NCAR Auto-Nowcaster, 1990s; Google MetNet and
  DeepMind DGMR for radar nowcasting). StormLattice's part is a calibrated, tested birth model
  turned into a route advisory.

## Responsible AI checklist

- [x] Briefing facts are computed by code and cited sentence by sentence, not taken from model memory
- [x] All calculations are done in code; the LLM's numbers are checked against its facts
- [x] A human makes the final decision: "Advisory only: the operator decides" on every card
- [x] Missing or stale radar gives "UNAVAILABLE ... treat as no-go", never a green card
- [x] Data timestamps (UTC) are on every frame, card and briefing
- [ ] Uncertainty: risk is a share of 200 simulated flights, but its Monte Carlo error (about ±2
      points near 10%) is not shown on the page yet
- [x] LLM answers are validated against a strict schema
- [ ] Prompt injection not tested (no user text reaches the LLM: its inputs are facts written by code)
- [x] No secrets in the repo (`.env` is gitignored); no personal data collected
- [x] Replayed data is labelled ("HISTORICAL REPLAY", the storm day and its split)
- [x] A held-out test set was run once and its accuracy is reported above
- [x] Prototype disclaimer in the page footer

## Quick start: the demo page, no data needed

The replay files for the three demo days are in git, so the page runs from a plain checkout:

```bash
git clone https://github.com/alexcozma-dev/stormlattice.git
cd stormlattice
python3 -m http.server 8000 -d web
# open http://localhost:8000/?day=20260806
```

## Setup for the pipeline

Python 3.10 (Linux or WSL2). Training used an NVIDIA GPU, but runs on a CPU too.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # pipeline + app
pip install -r requirements-train.txt    # training extras
pip install -e .
cp .env.example .env                     # LLM keys; only needed for scripts/build_briefings.py
pytest
```

Steps, in order. Storm days and splits are fixed in `config/days.yaml`; every setting is in
`config/settings.yaml`. Test-day steps refuse to run without `--final` (or `--allow-test-day`) and
log every opening to `data/test_opened.json`.

```bash
python -u scripts/fetch_archive.py             # MRMS frames for every day in days.yaml (large download)
python scripts/build_geography.py              # coast distances, water fraction
python scripts/build_labels.py --split train   # then --split validation
python scripts/build_tables.py --split train   # then --split validation
python scripts/train_birth.py                  # XGBoost + isotonic calibration -> artifacts/birth/
python scripts/build_labels.py --split test --final --reason "final evaluation"
python scripts/build_tables.py --split test --final --reason "final evaluation"
python scripts/evaluate.py --reason "final evaluation"   # writes docs/results.md
python scripts/build_replay.py 20260806 --allow-test-day       # page files for one day
python scripts/build_briefings.py 20260806 --allow-test-day --pause 1
```

## Deploy

One GCP VM (e2-small) behind Cloudflare. nginx serves `web/` from the checkout and proxies
`/health` and `/api/` to the API container. The replay files are in git, so a deploy is a pull:

```bash
# on the VM
~/stormlattice/deploy/deploy.sh     # git pull --ff-only, rebuild the container, wait for /health
```

Keys live only in `.env` on the machine that builds briefings. The page needs none.

## Data sources

- NOAA MRMS composite reflectivity, AWS Open Data (`s3://noaa-mrms-pds`): training, scoring, replay
- Natural Earth 1:10m land and lakes (public domain): geography features
- OpenStreetMap tiles (© OpenStreetMap contributors): the base map
- Not used yet: FAA NOTAM API (sandbox access granted), HRRR model fields

## Future work

- Sea-breeze fronts as density currents (two-layer shallow water) to predict where the Atlantic and
  Gulf fronts meet, as a feature, before any storm shows on radar.
- Storm life cycle: storms that grow, weaken and die (the survival table and lattice v1).
- The live MRMS feed, more routes and vertiports, a machine-readable advisory for dispatch tools.
- NOTAM free text read by the LLM, checked against the API's structured fields.
- Tuned hyperparameters and a neural-network nowcast as a comparison.

## Team and tools

Alex Cozma and Jefferson Rivera. Most of the code was written with Claude Code (Anthropic) and
reviewed diff by diff; the birth-label definition (`labels.py`) was written by hand. Claude also
reviewed the math and the results write-up. Briefings are written by google/gemini-3.8-flash via
OpenRouter, as described above.

## License

MIT. See `LICENSE`.
