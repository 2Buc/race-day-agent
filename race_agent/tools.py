"""The three deterministic tools, shared verbatim by the LLM agent loop, offline mode and the MCP server."""

from __future__ import annotations

import json
from datetime import date, datetime, timezone
from typing import Any, Callable

import httpx

from .engine import build_race_plan as _build_plan
from .gpx import GPXError, parse_gpx as _parse_gpx
from .models import AthleteProfile, Conditions, Course, Discipline, RacePlan, RaceSpec
from .open_meteo import fetch_conditions as _fetch


def parse_pace(value: str | float | int | None) -> float | None:
    """'4:24' -> 264.0 seconds; numbers pass through."""
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        return float(value)
    parts = value.strip().split(":")
    if len(parts) == 2:
        return int(parts[0]) * 60 + float(parts[1])
    return float(value)


def compact_course(course: Course) -> dict[str, Any]:
    return course.model_dump(mode="json", exclude={"profile"})


def compact_conditions(c: Conditions) -> dict[str, Any]:
    d = c.model_dump(mode="json", exclude={"hourly"})
    d["summary"] = {k: v for k, v in d["summary"].items() if v["n_hours"] and v["n_null"] < v["n_hours"]}
    return d


class ToolSession:
    """Holds course/conditions by id so an LLM never has to echo large payloads back."""

    def __init__(self, *, client: httpx.Client | None = None, today: date | None = None, now_fn: Callable[[], datetime] | None = None) -> None:
        self.client = client
        self.today = today
        self.now_fn = now_fn or (lambda: datetime.now(timezone.utc))
        self.courses: dict[str, Course] = {}
        self.conditions: dict[str, Conditions] = {}
        self.plans: list[RacePlan] = []

    # -- tools ------------------------------------------------------------------
    def parse_gpx(self, path: str | None = None, gpx_xml: str | None = None) -> dict[str, Any]:
        course = _parse_gpx(path, xml_text=gpx_xml)
        cid = f"course_{len(self.courses) + 1}"
        self.courses[cid] = course
        if path:
            self.courses[str(path)] = course
        return {"course_id": cid, **compact_course(course)}

    def fetch_conditions(self, lat: float, lon: float, date: str, start_time: str = "09:00", duration_hours: float = 3.0, discipline: str = "trail_run") -> dict[str, Any]:
        cond = _fetch(float(lat), float(lon), _date(date), start_time, float(duration_hours), Discipline(discipline), today=self.today, now=self.now_fn(), client=self.client)
        cid = f"conditions_{len(self.conditions) + 1}"
        self.conditions[cid] = cond
        return {"conditions_id": cid, **compact_conditions(cond)}

    def build_race_plan(
        self,
        discipline: str,
        date: str,
        start_time: str = "09:00",
        lat: float | None = None,
        lon: float | None = None,
        distance_km: float | None = None,
        course_id: str | None = None,
        gpx_path: str | None = None,
        conditions_id: str | None = None,
        threshold_pace: str | float | None = None,
        css_per_100m: str | float | None = None,
        wetsuit_allowed: bool = True,
        body_mass_kg: float = 70.0,
        sweat_rate_ml_per_h: float | None = None,
        carb_tolerance_g_per_h: float = 90.0,
        name: str = "Race",
    ) -> dict[str, Any]:
        course = None
        if course_id:
            if course_id not in self.courses:
                raise ValueError(f"Unknown course_id {course_id!r}; call parse_gpx first")
            course = self.courses[course_id]
        elif gpx_path:
            course = self.courses.get(gpx_path) or _parse_gpx(gpx_path)
        if lat is None or lon is None:
            if course is None or course.start_lat is None:
                raise ValueError("lat/lon required when no GPX course is given")
            lat, lon = course.start_lat, course.start_lon
        cond = None
        if conditions_id:
            if conditions_id not in self.conditions:
                raise ValueError(f"Unknown conditions_id {conditions_id!r}; call fetch_conditions first")
            cond = self.conditions[conditions_id]
        spec = RaceSpec(
            name=name,
            discipline=Discipline(discipline),
            date=_date(date),
            start_time=start_time,
            lat=float(lat),
            lon=float(lon),
            distance_km=distance_km,
            wetsuit_allowed=wetsuit_allowed,
            athlete=AthleteProfile(
                threshold_pace_s_per_km=parse_pace(threshold_pace),
                css_s_per_100m=parse_pace(css_per_100m),
                body_mass_kg=body_mass_kg,
                sweat_rate_ml_per_h=sweat_rate_ml_per_h,
                carb_tolerance_g_per_h=carb_tolerance_g_per_h,
            ),
        )
        plan = _build_plan(spec, course, cond, now=self.now_fn())
        self.plans.append(plan)
        return plan.model_dump(mode="json")

    # -- dispatch -----------------------------------------------------------------
    def dispatch(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        fn = {"parse_gpx": self.parse_gpx, "fetch_conditions": self.fetch_conditions, "build_race_plan": self.build_race_plan}.get(name)
        if fn is None:
            return {"status": "TOOL_ERROR", "error": f"unknown tool {name}"}
        try:
            return fn(**args)
        except (GPXError, ValueError, TypeError) as exc:
            return {"status": "TOOL_ERROR", "error": str(exc)}


def _date(value: str | date) -> date:
    return value if isinstance(value, date) else date.fromisoformat(value)


_DISC = {"type": "string", "enum": [d.value for d in Discipline]}
TOOL_SPECS: list[dict[str, Any]] = [
    {
        "name": "parse_gpx",
        "description": "Parse a GPX file into distance, smoothed elevation gain/loss and per-km segments. Returns course_id for build_race_plan.",
        "input_schema": {"type": "object", "properties": {"path": {"type": "string", "description": "Path to a .gpx file"}, "gpx_xml": {"type": "string", "description": "Raw GPX XML (alternative to path)"}}},
    },
    {
        "name": "fetch_conditions",
        "description": "Fetch live race-window conditions from Open-Meteo Forecast (+ Marine for swims). Enforces forecast horizons (weather 14 d, marine 7 d) and reports status OK / PARTIAL_DATA / STALE_DATA / OUT_OF_HORIZON with missing_fields. Unknown values are null, never estimated.",
        "input_schema": {
            "type": "object",
            "properties": {
                "lat": {"type": "number"},
                "lon": {"type": "number"},
                "date": {"type": "string", "description": "YYYY-MM-DD, venue local"},
                "start_time": {"type": "string", "description": "HH:MM venue local"},
                "duration_hours": {"type": "number"},
                "discipline": _DISC,
            },
            "required": ["lat", "lon", "date", "discipline"],
        },
    },
    {
        "name": "build_race_plan",
        "description": "Deterministic pacing (Riegel + Minetti grade cost + heat), fuelling (carbs/fluid/sodium) and gear plan. Passes data status through the guardrail gate; non-OK status yields an UNVERIFIED baseline.",
        "input_schema": {
            "type": "object",
            "properties": {
                "discipline": _DISC,
                "date": {"type": "string"},
                "start_time": {"type": "string"},
                "lat": {"type": "number"},
                "lon": {"type": "number"},
                "distance_km": {"type": "number"},
                "course_id": {"type": "string"},
                "gpx_path": {"type": "string"},
                "conditions_id": {"type": "string"},
                "threshold_pace": {"type": "string", "description": "Run threshold pace m:ss per km"},
                "css_per_100m": {"type": "string", "description": "Swim CSS m:ss per 100 m"},
                "wetsuit_allowed": {"type": "boolean"},
                "body_mass_kg": {"type": "number"},
                "sweat_rate_ml_per_h": {"type": "number"},
                "carb_tolerance_g_per_h": {"type": "number"},
                "name": {"type": "string"},
            },
            "required": ["discipline", "date"],
        },
    },
]


def to_json(obj: Any) -> str:
    return json.dumps(obj, default=str, separators=(",", ":"))
