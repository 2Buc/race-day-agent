"""MCP server (stdio) exposing the deterministic tools to Claude Desktop, Cursor or any MCP host."""

from __future__ import annotations

from typing import Any

try:  # mcp >= 2
    from mcp.server.mcpserver import MCPServer as _Server
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as _Server  # type: ignore[no-redef]

from .tools import ToolSession

INSTRUCTIONS = (
    "Race-day & conditions tools. Call parse_gpx (optional) -> fetch_conditions -> build_race_plan with the returned ids. "
    "Respect the status field: anything other than OK means the plan is an unverified baseline; never invent conditions."
)

server = _Server("race-day-agent", instructions=INSTRUCTIONS)
session = ToolSession()


@server.tool()
def parse_gpx(path: str | None = None, gpx_xml: str | None = None) -> dict[str, Any]:
    """Parse a GPX file (path) or raw GPX XML into distance, elevation gain/loss and per-km segments. Returns course_id."""
    return session.dispatch("parse_gpx", {"path": path, "gpx_xml": gpx_xml})


@server.tool()
def fetch_conditions(lat: float, lon: float, date: str, discipline: str, start_time: str = "09:00", duration_hours: float = 3.0) -> dict[str, Any]:
    """Live Open-Meteo weather (+ marine for open_water_swim) for the race window. Enforces 14-day weather / 7-day marine horizons; returns status OK, PARTIAL_DATA, STALE_DATA or OUT_OF_HORIZON with missing_fields and a conditions_id. Discipline: open_water_swim | trail_run | road_run."""
    return session.dispatch("fetch_conditions", {"lat": lat, "lon": lon, "date": date, "start_time": start_time, "duration_hours": duration_hours, "discipline": discipline})


@server.tool()
def build_race_plan(
    discipline: str,
    date: str,
    start_time: str = "09:00",
    lat: float | None = None,
    lon: float | None = None,
    distance_km: float | None = None,
    course_id: str | None = None,
    gpx_path: str | None = None,
    conditions_id: str | None = None,
    threshold_pace: str | None = None,
    css_per_100m: str | None = None,
    wetsuit_allowed: bool = True,
    body_mass_kg: float = 70.0,
    sweat_rate_ml_per_h: float | None = None,
    carb_tolerance_g_per_h: float = 90.0,
    name: str = "Race",
) -> dict[str, Any]:
    """Deterministic pacing / fuelling / gear plan behind the guardrail gate. Pass conditions_id from fetch_conditions; without it the plan is an UNVERIFIED baseline."""
    args = {k: v for k, v in locals().items() if v is not None}
    return session.dispatch("build_race_plan", args)


def main() -> None:
    server.run("stdio")


if __name__ == "__main__":
    main()
