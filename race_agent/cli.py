"""Command-line entry point: race-agent plan | gpx | conditions."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date, timedelta

from .agent import RaceAgent, pick_provider
from .gpx import parse_gpx
from .models import AthleteProfile, Discipline, RaceSpec
from .render import render_plan
from .tools import ToolSession, parse_pace


def parse_date(value: str) -> date:
    v = value.strip().lower()
    if v == "today":
        return date.today()
    if v == "tomorrow":
        return date.today() + timedelta(days=1)
    if v.startswith("+"):
        return date.today() + timedelta(days=int(v[1:]))
    return date.fromisoformat(value)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="race-agent", description="Race-day & conditions agent")
    sub = p.add_subparsers(dest="cmd", required=True)
    pl = sub.add_parser("plan", help="Build a race-day plan")
    pl.add_argument("--name", default="Race")
    pl.add_argument("--discipline", required=True, choices=[d.value for d in Discipline])
    pl.add_argument("--date", required=True, type=parse_date, help="YYYY-MM-DD, today, tomorrow or +N days")
    pl.add_argument("--start", default="09:00", help="HH:MM venue local")
    pl.add_argument("--lat", type=float)
    pl.add_argument("--lon", type=float)
    pl.add_argument("--gpx")
    pl.add_argument("--distance-km", type=float)
    pl.add_argument("--threshold-pace", help="run threshold pace m:ss/km")
    pl.add_argument("--css", help="swim CSS m:ss/100 m")
    pl.add_argument("--no-wetsuit", action="store_true", help="marine-swim rules: wetsuits not allowed")
    pl.add_argument("--body-mass", type=float, default=70.0)
    pl.add_argument("--sweat-rate", type=float)
    pl.add_argument("--carb-tolerance", type=float, default=90.0)
    pl.add_argument("--deterministic", action="store_true", help="no LLM; same tool pipeline")
    pl.add_argument("--provider", choices=["anthropic", "openai", "deterministic"])
    pl.add_argument("--model")
    pl.add_argument("--json", action="store_true")
    g = sub.add_parser("gpx", help="Summarise a GPX file")
    g.add_argument("path")
    c = sub.add_parser("conditions", help="Fetch conditions only")
    c.add_argument("--lat", type=float, required=True)
    c.add_argument("--lon", type=float, required=True)
    c.add_argument("--date", required=True, type=parse_date)
    c.add_argument("--start", default="09:00")
    c.add_argument("--hours", type=float, default=3.0)
    c.add_argument("--discipline", default="trail_run", choices=[d.value for d in Discipline])
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    if a.cmd == "gpx":
        course = parse_gpx(a.path)
        print(f"{course.name or a.path}: {course.distance_km:.2f} km, +{course.gain_m:.0f}/-{course.loss_m:.0f} m, ele {course.min_ele_m}-{course.max_ele_m} m, {course.point_count} pts, loop={course.is_loop}")
        for s in course.segments:
            print(f"  km {s.start_km:>6.2f}-{s.end_km:<6.2f} +{s.gain_m:>4.0f} -{s.loss_m:>4.0f} m")
        return 0
    if a.cmd == "conditions":
        res = ToolSession().fetch_conditions(a.lat, a.lon, a.date.isoformat(), a.start, a.hours, a.discipline)
        print(json.dumps(res, indent=2, default=str))
        return 0

    lat, lon = a.lat, a.lon
    if (lat is None or lon is None) and a.gpx:
        c = parse_gpx(a.gpx)
        lat, lon = c.start_lat, c.start_lon
    if lat is None or lon is None:
        print("error: --lat/--lon required without --gpx", file=sys.stderr)
        return 2
    if not a.gpx and not a.distance_km:
        print("error: --gpx or --distance-km required", file=sys.stderr)
        return 2
    spec = RaceSpec(
        name=a.name,
        discipline=Discipline(a.discipline),
        date=a.date,
        start_time=a.start,
        lat=lat,
        lon=lon,
        distance_km=a.distance_km,
        wetsuit_allowed=not a.no_wetsuit,
        athlete=AthleteProfile(threshold_pace_s_per_km=parse_pace(a.threshold_pace), css_s_per_100m=parse_pace(a.css), body_mass_kg=a.body_mass, sweat_rate_ml_per_h=a.sweat_rate, carb_tolerance_g_per_h=a.carb_tolerance),
    )
    provider = "deterministic" if a.deterministic else pick_provider(a.provider)
    result = RaceAgent(provider, model=a.model).run(spec, a.gpx)
    if a.json:
        print(json.dumps({"mode": result.mode, "briefing": result.briefing, "tool_calls": result.tool_calls, "guardrail_violations": result.guardrail_violations, "plan": result.plan.model_dump(mode="json")}, indent=2, default=str))
    else:
        print(f"[mode: {result.mode} | tools: {' -> '.join(c['tool'] for c in result.tool_calls)}]")
        if result.guardrail_violations:
            print("[guardrail: LLM narrative replaced: " + "; ".join(result.guardrail_violations) + "]")
        print(render_plan(result.plan, result.briefing))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
