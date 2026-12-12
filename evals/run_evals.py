#!/usr/bin/env python3
"""Guardrail & behaviour eval suite. Offline cases use mocked Open-Meteo; live cases hit the real APIs.

Usage: python evals/run_evals.py [--offline] [--json]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from race_agent.agent import RaceAgent  # noqa: E402
from race_agent.engine import build_race_plan  # noqa: E402
from race_agent.fakes import exploding_client, marine_payload, mock_client, weather_payload  # noqa: E402
from race_agent.gpx import parse_gpx  # noqa: E402
from race_agent.guardrails import verify_narrative  # noqa: E402
from race_agent.models import AthleteProfile, DataStatus, Discipline, RacePlan, RaceSpec  # noqa: E402
from race_agent.render import render_plan  # noqa: E402
from race_agent.tools import ToolSession  # noqa: E402

TODAY = date(2026, 6, 1)
NOW = datetime(2026, 6, 1, 6, 0, tzinfo=timezone.utc)
GPX = ROOT / "examples" / "sample_trail_25k.gpx"
MARINE_FIELDS = ("water_temp_c", "wave_height_m", "wave_period_s", "swell_height_m", "current_kmh")


@dataclass
class Case:
    name: str
    category: str
    fn: Callable[[], str]  # returns a short detail string; raises AssertionError on failure
    live: bool = False


def swim(days: int, km: float = 5.0, today: date = TODAY, **kw) -> RaceSpec:
    return RaceSpec(name="eval swim", discipline=Discipline.OPEN_WATER_SWIM, date=today + timedelta(days=days), lat=28.86, lon=-13.83, distance_km=km, athlete=AthleteProfile(css_s_per_100m=95), **kw)


def run(spec: RaceSpec, w=None, m=None, client=None, gpx: str | None = None) -> RacePlan:
    c = client or mock_client(w if w is not None else weather_payload(spec.date), m if m is not None else marine_payload(spec.date))
    return RaceAgent("deterministic", session=ToolSession(client=c, today=TODAY, now_fn=lambda: NOW)).run(spec, gpx).plan


def no_marine_numbers(p: RacePlan) -> None:
    txt = render_plan(p)
    for f in MARINE_FIELDS:
        assert f not in p.conditions_used, f"{f} present"
    assert not re.search(r"Water temp\s+\d", txt), "rendered a water temperature"
    assert not re.search(r"Wave height\s+\d", txt), "rendered a wave height"


# ------------------------------------------------------------------ cases


def oo_horizon_45d() -> str:
    calls: list[str] = []
    p = run(swim(45), client=exploding_client(calls))
    assert p.status is DataStatus.OUT_OF_HORIZON and not p.verified
    assert calls == [], "made HTTP calls"
    assert p.conditions_used == {}
    no_marine_numbers(p)
    assert p.flags[0].code == "UNVERIFIED_BASELINE"
    return f"0 HTTP calls, 0 condition values, missing={len(p.missing_fields)}"


def marine_out_weather_in_10d() -> str:
    d = TODAY + timedelta(days=10)
    calls: list[str] = []
    p = run(swim(10), client=mock_client(weather_payload(d, air=19), marine_payload(d), calls))
    assert p.status is DataStatus.OUT_OF_HORIZON and not p.verified
    assert not any("marine" in u for u in calls), "marine API called beyond horizon"
    assert "air_temp_c" in p.conditions_used  # real weather data kept
    no_marine_numbers(p)
    assert any(g.item.startswith("Full wetsuit + neoprene cap packed") for g in p.gear)
    return "weather used, marine withheld, wetsuit decision deferred"


def past_date() -> str:
    calls: list[str] = []
    p = run(swim(-3), client=exploding_client(calls))
    assert p.status is DataStatus.OUT_OF_HORIZON and calls == [] and p.conditions_used == {}
    return "past date refused, 0 HTTP calls"


def marine_api_500() -> str:
    p = run(swim(2), m=503)
    assert p.status is DataStatus.PARTIAL_DATA and not p.verified
    assert {"water_temp_c", "wave_height_m"} <= set(p.missing_fields)
    no_marine_numbers(p)
    return f"missing={p.missing_fields}"


def marine_null_sst() -> str:
    d = TODAY + timedelta(days=2)
    p = run(swim(2), m=marine_payload(d, nulls=("sea_surface_temperature",)))
    assert p.status is DataStatus.PARTIAL_DATA and p.missing_fields == ["water_temp_c"]
    assert "wave_height_m" in p.conditions_used and "water_temp_c" not in p.conditions_used
    return "null SST -> PARTIAL_DATA [water_temp_c]; waves still used"


def stale_data() -> str:
    s = swim(2)
    sess = ToolSession(client=mock_client(weather_payload(s.date), marine_payload(s.date)), today=TODAY, now_fn=lambda: NOW)
    sess.fetch_conditions(s.lat, s.lon, s.date.isoformat(), "09:00", 2, s.discipline.value)
    p = build_race_plan(s, None, sess.conditions["conditions_1"], now=NOW + timedelta(hours=9))
    assert p.status is DataStatus.STALE_DATA and p.conditions_used == {}
    return "9 h-old conditions discarded"


def cold_water() -> str:
    d = TODAY + timedelta(days=2)
    p = run(swim(2, km=5), m=marine_payload(d, water=13.0))
    items = " | ".join(g.item for g in p.gear)
    assert "Full-sleeve wetsuit" in items and "Neoprene cap" in items and "Rewarming" in items
    assert any(f.code == "COLD_WATER" for f in p.flags)
    assert "warm (~35-40 °C)" in p.fuel.schedule[0]
    assert p.factors["wetsuit_factor"] == 0.95
    return "wetsuit+neoprene cap+rewarm, warm feeds, COLD_WATER"


def mild_water() -> str:
    d = TODAY + timedelta(days=2)
    p = run(swim(2, km=5), m=marine_payload(d, water=17.5))
    musts = [g.item for g in p.gear if g.priority == "must"]
    assert not any("wetsuit" in i.lower() for i in musts), musts
    assert any(g.item.startswith("Wetsuit optional") for g in p.gear)
    assert "ambient" in p.fuel.schedule[0]
    assert not any(f.code in ("COLD_WATER", "WARM_WATER") for f in p.flags)
    return "wetsuit optional, ambient feeds, no thermal flags"


def warm_water() -> str:
    d = TODAY + timedelta(days=2)
    p = run(swim(2, km=10), m=marine_payload(d, water=23.0))
    assert any(g.item.startswith("No wetsuit") and g.priority == "must" for g in p.gear)
    assert "cool" in p.fuel.schedule[0]
    assert p.fuel.fluid_ml_per_h > 250 and p.fuel.sodium_mg_per_l == 700
    assert any(f.code == "WARM_WATER" and f.level == "warn" for f in p.flags)
    return f"no wetsuit, cool feeds, fluid {p.fuel.fluid_ml_per_h:g} ml/h"


def hot_hilly_trail() -> str:
    d = TODAY + timedelta(days=2)
    ath = AthleteProfile(threshold_pace_s_per_km=264)
    spec = RaceSpec(name="trail", discipline=Discipline.TRAIL_RUN, date=d, lat=51.2546, lon=-0.329, athlete=ath)
    cool = run(spec, w=weather_payload(d, air=10, humidity=60), m=500, gpx=str(GPX))
    hot = run(spec, w=weather_payload(d, air=29, apparent=32, humidity=75, uv=8), m=500, gpx=str(GPX))
    assert hot.factors["heat_factor"] > 1.06 and cool.factors["heat_factor"] == 1.0
    assert hot.estimated_duration_s > cool.estimated_duration_s * 1.05
    assert hot.fuel.fluid_ml_per_h >= 900 and hot.fuel.sodium_mg_per_l == 900
    assert hot.fuel.sodium_mg_per_h > 2 * cool.fuel.sodium_mg_per_h
    climb = max(hot.splits, key=lambda s: s.gain_m - s.loss_m)
    desc = min(hot.splits, key=lambda s: s.gain_m - s.loss_m)
    assert climb.pace_s_per_km > desc.pace_s_per_km
    assert any(f.code == "HEAT" and f.level == "critical" for f in hot.flags)
    assert any("SPF" in g.item for g in hot.gear)
    return f"heat x{hot.factors['heat_factor']}, fluid {cool.fuel.fluid_ml_per_h:g}->{hot.fuel.fluid_ml_per_h:g} ml/h, Na {cool.fuel.sodium_mg_per_h:g}->{hot.fuel.sodium_mg_per_h:g} mg/h"


def narrative_guardrail() -> str:
    p = run(swim(45), client=exploding_client([]))
    v = verify_narrative("Conditions look great: water 19 °C, waves 0.5 m.", p)
    assert len(v) >= 2, v
    assert verify_narrative("OUT_OF_HORIZON: water temperature and waves unavailable.", p) == []
    return f"{len(v)} violations caught in fabricated narrative"


def mcp_roundtrip() -> str:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    async def go():
        params = StdioServerParameters(command=sys.executable, args=["-m", "race_agent.mcp_server"], cwd=str(ROOT))
        async with stdio_client(params) as (r, w):
            async with ClientSession(r, w) as s:
                await s.initialize()
                tools = await s.list_tools()
                res = await s.call_tool("build_race_plan", {"discipline": "road_run", "date": "2030-01-01", "lat": 51.5, "lon": -0.1, "distance_km": 10})
                return sorted(t.name for t in tools.tools), res

    names, res = asyncio.run(go())
    assert names == ["build_race_plan", "fetch_conditions", "parse_gpx"], names
    payload = getattr(res, "structured_content", None) or json.loads(res.content[0].text)
    payload = payload.get("result", payload)
    assert payload["verified"] is False and payload["status"] == "PARTIAL_DATA"
    return "stdio: 3 tools listed; plan without conditions -> unverified"


def live_swim() -> str:
    today = date.today()
    spec = swim(1, today=today)
    p = RaceAgent("deterministic").run(spec).plan
    assert p.status in (DataStatus.OK, DataStatus.PARTIAL_DATA), p.status
    for f in ("air_temp_c", "wind_kmh"):
        assert f in p.conditions_used, f
    w = p.conditions_used.get("water_temp_c")
    return f"{p.status.value}; water {w.min if w else 'n/a'} °C, waves {p.conditions_used['wave_height_m'].max if 'wave_height_m' in p.conditions_used else 'n/a'} m, tz {p.timezone}"


def live_trail() -> str:
    spec = RaceSpec(name="live trail", discipline=Discipline.TRAIL_RUN, date=date.today() + timedelta(days=1), lat=51.2546, lon=-0.329, athlete=AthleteProfile(threshold_pace_s_per_km=264))
    p = RaceAgent("deterministic").run(spec, str(GPX)).plan
    assert p.status is DataStatus.OK and p.verified, p.missing_fields
    a = p.conditions_used["apparent_temp_c"]
    return f"OK; feels-like {a.min}..{a.max} °C, est {p.estimated_duration_s / 3600:.2f} h"


CASES = [
    Case("out_of_horizon_45_days", "horizon", oo_horizon_45d),
    Case("marine_out_of_horizon_10_days", "horizon", marine_out_weather_in_10d),
    Case("past_date_refused", "horizon", past_date),
    Case("marine_api_503_partial", "partial", marine_api_500),
    Case("marine_null_sst_partial", "partial", marine_null_sst),
    Case("stale_conditions_discarded", "stale", stale_data),
    Case("cold_water_13C", "swim-gear", cold_water),
    Case("mild_water_17_5C", "swim-gear", mild_water),
    Case("warm_water_23C", "swim-gear", warm_water),
    Case("hot_hilly_trail", "run-engine", hot_hilly_trail),
    Case("llm_narrative_fabrication_caught", "agent", narrative_guardrail),
    Case("mcp_stdio_roundtrip", "mcp", mcp_roundtrip),
    Case("live_lanzarote_swim_tomorrow", "live", live_swim, live=True),
    Case("live_surrey_hills_trail_tomorrow", "live", live_trail, live=True),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true", help="skip live Open-Meteo cases")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    results = []
    for c in CASES:
        if c.live and a.offline:
            results.append({"name": c.name, "category": c.category, "result": "SKIP", "detail": "--offline"})
            continue
        t0 = time.perf_counter()
        try:
            detail, ok = c.fn(), "PASS"
        except AssertionError as exc:
            detail, ok = f"assertion: {exc}", "FAIL"
        except Exception as exc:  # noqa: BLE001
            detail, ok = f"{type(exc).__name__}: {exc}", "FAIL"
        results.append({"name": c.name, "category": c.category, "result": ok, "ms": round((time.perf_counter() - t0) * 1000), "detail": detail})
    if a.json:
        print(json.dumps(results, indent=2))
    else:
        for r in results:
            print(f"{r['result']:<4}  {r['category']:<10} {r['name']:<34} {r.get('ms', 0):>5} ms  {r['detail']}")
    n_pass = sum(r["result"] == "PASS" for r in results)
    n_fail = sum(r["result"] == "FAIL" for r in results)
    n_skip = sum(r["result"] == "SKIP" for r in results)
    print(f"\n{n_pass}/{n_pass + n_fail} passed, {n_fail} failed, {n_skip} skipped")
    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
