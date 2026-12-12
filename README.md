# Race-day & conditions agent

**Turns a GPX file (or a distance), a venue and a date into a race-day pacing, fuelling and gear plan from live Open-Meteo weather and marine forecasts. It refuses to invent conditions it cannot verify.**

LLMs are good at orchestration and explanation, and unreliable at arithmetic and at admitting a forecast doesn't exist yet. So this agent splits the work:

- **Deterministic code does deterministic work.** GPX parsing, elevation smoothing, grade-adjusted pacing (Riegel + Minetti energy cost), heat slowdown, carb/fluid/sodium maths and wetsuit/thermal thresholds are all pure, unit-tested Python.
- **Live data, no API keys.** The free [Open-Meteo Forecast](https://open-meteo.com/en/docs) and [Marine](https://open-meteo.com/en/docs/marine-weather-api) APIs.
- **A guardrail gate, not a hopeful prompt.** Every conditions payload carries a status: `OK`, `PARTIAL_DATA`, `STALE_DATA` or `OUT_OF_HORIZON`. Anything other than `OK` produces an **UNVERIFIED baseline plan**. Missing values stay `null` and are listed by name; no "typical" values are filled in. Any LLM narrative is checked number by number against the tool outputs and replaced if it quotes something the tools never returned.
- **Two ways in.** A tool-calling agent loop and CLI (Anthropic or OpenAI, or `--deterministic` with no key needed), and an **MCP server** that exposes the same tools to Claude Desktop, Cursor or any MCP host.

## Architecture

```mermaid
flowchart LR
    A[CLI] --> L
    M[MCP client<br/>Claude Desktop / Cursor] --> S[MCP server<br/>stdio]
    S --> T
    L[Agent loop<br/>Anthropic / OpenAI tool-calling<br/>or deterministic orchestrator] --> T
    subgraph T[Deterministic tools]
        G[parse_gpx<br/>distance, smoothed elevation, per-km segments]
        C[fetch_conditions<br/>Open-Meteo Forecast + Marine<br/>horizon & null checks]
        P[build_race_plan<br/>pacing / fuelling / gear engine]
    end
    G --> P
    C --> P
    P --> X{Guardrail gate<br/>status, staleness,<br/>location/date match}
    X -->|OK| V[Verified plan]
    X -->|PARTIAL / STALE / OUT_OF_HORIZON| U[Unverified baseline<br/>+ missing fields listed]
    V --> N[Narrative check<br/>numbers must exist in tool output]
    U --> N
```

| Guardrail | Rule |
|---|---|
| Forecast horizon | Weather ≤ 14 days, marine ≤ 7 days (both conservative). Beyond that, or for a past date: `OUT_OF_HORIZON`, and the out-of-range API is **not called**. |
| API failure / nulls | Any required field that is null or missing for the race window gives `PARTIAL_DATA`, with the field named (e.g. `water_temp_c (2/4 h null)`). |
| Staleness | Conditions older than 6 h when the plan is built are discarded, not reused (`STALE_DATA`). |
| Mismatch | Conditions for another date, or more than 25 km from the venue, are discarded. |
| Plan provenance | The plan always comes from `build_race_plan`. If the LLM skips it, the deterministic pipeline runs instead. |
| Narrative | Every °C / m / km/h / % number in the LLM text must appear in the tool outputs, and a non-OK status must be stated. Otherwise the deterministic briefing replaces the LLM text. |

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # or: pip install -r requirements.txt

# Open-water swim tomorrow at Playa Blanca, Lanzarote (no API key needed)
race-agent plan --name "Playa Blanca 5K" --discipline open_water_swim \
  --date tomorrow --start 09:00 --lat 28.86 --lon -13.83 --distance-km 5 --css 1:35 --deterministic

# Trail race from a GPX file (venue taken from the first track point)
race-agent plan --name "Surrey Hills Trail 25K" --discipline trail_run \
  --gpx examples/sample_trail_25k.gpx --date tomorrow --threshold-pace 4:24 --deterministic

# Guardrail demo: 45 days out gives OUT_OF_HORIZON and a baseline only
race-agent plan --discipline open_water_swim --date +45 --lat 28.86 --lon -13.83 --distance-km 5

# LLM tool-calling mode: set a key (optional: RACE_AGENT_MODEL)
export ANTHROPIC_API_KEY=...       # or OPENAI_API_KEY=...
race-agent plan ... --provider anthropic --json

# MCP server (stdio)
race-agent-mcp                     # or: python -m race_agent.mcp_server

# Tests and evals
pytest                             # RACE_AGENT_LIVE=1 pytest adds a live Open-Meteo test
python evals/run_evals.py          # add --offline to skip the live cases
```

### MCP host config (Claude Desktop / Cursor)

```json
{
  "mcpServers": {
    "race-day-agent": { "command": "/path/to/race-day-agent/.venv/bin/race-agent-mcp" }
  }
}
```

Tools: `parse_gpx(path | gpx_xml)` → `course_id`; `fetch_conditions(lat, lon, date, discipline, start_time, duration_hours)` → `conditions_id` + status; `build_race_plan(..., course_id, conditions_id)` → plan.

## How the engine decides

- **Pacing (run):** threshold pace → Riegel race pace over the *flat-equivalent* distance. Each 100 m step is weighted by Minetti's grade cost curve (downhill benefit capped at 15%, braking penalty below −10%), × 1.06 for trail surface, × heat factor (+0.4%/°C of feels-like above 15 °C, +1% if humid).
- **Pacing (swim):** CSS × distance factor × wetsuit (0.95 when legal and water < 21 °C) × waves (+6% per metre above 0.5 m). With unknown water temperature, no wetsuit benefit is assumed.
- **Fuel:** carbs 0 / 30 / 60 / 90 g/h by duration (capped at gut tolerance). Fluid scales with feels-like (run) or water temperature (swim), or 80% of a measured sweat rate. Sodium 500 / 700 / 900 mg/L by heat. Swim feeds every 30 min from 0:45 (warm below 16 °C, cool from 21 °C).
- **Swim thermal bands:** <12 extreme cold · <14 cold · <16 cool (World Triathlon age-group wetsuit mandatory ≤ 15.9 °C) · 16–19 mild · 19–21 temperate · 21–24.6 warm · ≥ 24.6 hot (wetsuit forbidden).

## Eval results

`python evals/run_evals.py` on 12 Dec 2026 (live cases hit Open-Meteo for 13 Dec 2026):

```text
PASS  horizon    out_of_horizon_45_days                 1 ms  0 HTTP calls, 0 condition values, missing=4
PASS  horizon    marine_out_of_horizon_10_days          2 ms  weather used, marine withheld, wetsuit decision deferred
PASS  horizon    past_date_refused                      0 ms  past date refused, 0 HTTP calls
PASS  partial    marine_api_503_partial                 1 ms  missing=['water_temp_c', 'wave_height_m']
PASS  partial    marine_null_sst_partial                1 ms  null SST -> PARTIAL_DATA [water_temp_c]; waves still used
PASS  stale      stale_conditions_discarded             1 ms  9 h-old conditions discarded
PASS  swim-gear  cold_water_13C                         1 ms  wetsuit+neoprene cap+rewarm, warm feeds, COLD_WATER
PASS  swim-gear  mild_water_17_5C                       1 ms  wetsuit optional, ambient feeds, no thermal flags
PASS  swim-gear  warm_water_23C                         1 ms  no wetsuit, cool feeds, fluid 375 ml/h
PASS  run-engine hot_hilly_trail                       22 ms  heat x1.078, fluid 400->1000 ml/h, Na 200->900 mg/h
PASS  agent      llm_narrative_fabrication_caught       1 ms  3 violations caught in fabricated narrative
PASS  mcp        mcp_stdio_roundtrip                 1120 ms  stdio: 3 tools listed; plan without conditions -> unverified
PASS  live       live_lanzarote_swim_tomorrow        1259 ms  OK; water 21.4 °C, waves 0.66 m, tz Atlantic/Canary
PASS  live       live_surrey_hills_trail_tomorrow     664 ms  OK; feels-like 4.3..5.6 °C, est 2.29 h

14/14 passed, 0 failed, 0 skipped
```

`pytest`: **39 passed, 1 skipped** (40/40 with `RACE_AGENT_LIVE=1`).

## Repo layout

```text
race_agent/
  models.py       typed contracts (Pydantic): Course, Conditions, RaceSpec, RacePlan, DataStatus
  gpx.py          GPX → course (haversine, 25 m resample, smoothing, per-km gain/loss)
  open_meteo.py   live Forecast + Marine fetch, normalisation, horizon/null guardrails
  engine.py       pacing / fuelling / gear engine + guardrail gate (pure functions)
  tools.py        the 3 tools + JSON schemas, shared by agent and MCP server
  agent.py        Anthropic/OpenAI tool-calling loop + deterministic orchestrator
  guardrails.py   narrative verifier + deterministic briefing
  render.py       terminal rendering
  cli.py          race-agent CLI
  mcp_server.py   stdio MCP server (mcp SDK v1 or v2)
  fakes.py        Open-Meteo test doubles (httpx.MockTransport)
evals/run_evals.py
tests/
examples/sample_trail_25k.gpx
scripts/make_sample_gpx.py
```

**Sample GPX:** the loop geometry over Box Hill, Headley Heath, Norbury Park and Ranmore (Surrey Hills) is synthetic. The elevations are real Copernicus DEM values from the Open-Meteo Elevation API (`scripts/make_sample_gpx.py`). Don't use it for navigation.

## Limits (v1)

- Forecasts aren't official race readings. On race morning, always check the organiser's water temperature and safety decisions.
- Currents are reported but not projected onto the course direction. Aid-station positions aren't modelled yet.
- The fuelling and thermal rules are general sports-science guidance, not medical advice.

Data: [Open-Meteo.com](https://open-meteo.com/) (CC BY 4.0). Licence: MIT.
