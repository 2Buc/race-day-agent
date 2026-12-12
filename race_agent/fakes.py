"""Deterministic Open-Meteo test doubles (httpx.MockTransport) used by tests and evals."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any, Callable

import httpx

from .open_meteo import MARINE_VARS, WEATHER_VARS


def _times(d: date, days: int = 1) -> list[str]:
    return [f"{(d + timedelta(days=k)).isoformat()}T{h:02d}:00" for k in range(days) for h in range(24)]


def weather_payload(d: date, *, air: float = 15.0, apparent: float | None = None, humidity: float = 60.0, precip_prob: float = 10.0, wind: float = 12.0, gust: float = 20.0, uv: float = 3.0, cloud: float = 40.0, nulls: tuple[str, ...] = ()) -> dict[str, Any]:
    t = _times(d)
    vals = {
        "temperature_2m": air,
        "apparent_temperature": air if apparent is None else apparent,
        "relative_humidity_2m": humidity,
        "dew_point_2m": air - 5,
        "precipitation_probability": precip_prob,
        "precipitation": 0.0,
        "wind_speed_10m": wind,
        "wind_gusts_10m": gust,
        "wind_direction_10m": 200.0,
        "uv_index": uv,
        "cloud_cover": cloud,
    }
    hourly: dict[str, Any] = {"time": t}
    for k in WEATHER_VARS:
        hourly[k] = [None if k in nulls else vals[k]] * len(t)
    return {"latitude": 0, "longitude": 0, "timezone": "Europe/London", "hourly": hourly, "daily": {"time": [d.isoformat()], "sunrise": [f"{d}T07:50"], "sunset": [f"{d}T16:00"]}}


def marine_payload(d: date, *, water: float | None = 18.0, wave: float | None = 0.6, period: float = 8.0, swell: float = 0.4, current: float = 0.5, nulls: tuple[str, ...] = (), lat: float = 0.0, lon: float = 0.0) -> dict[str, Any]:
    t = _times(d)
    vals = {"sea_surface_temperature": water, "wave_height": wave, "wave_period": period, "swell_wave_height": swell, "ocean_current_velocity": current}
    hourly: dict[str, Any] = {"time": t}
    for k in MARINE_VARS:
        hourly[k] = [None if k in nulls else vals[k]] * len(t)
    return {"latitude": lat, "longitude": lon, "timezone": "Europe/London", "hourly": hourly}


def mock_client(weather: dict[str, Any] | int | None, marine: dict[str, Any] | int | None = None, calls: list[str] | None = None) -> httpx.Client:
    """Client whose forecast/marine endpoints return the given payloads, or an HTTP status code (int)."""
    log = calls if calls is not None else []

    def handler(request: httpx.Request) -> httpx.Response:
        log.append(str(request.url))
        body = marine if "marine" in request.url.host else weather
        if body is None:
            raise httpx.ConnectError("simulated network failure", request=request)
        if isinstance(body, int):
            return httpx.Response(body, json={"error": True, "reason": "simulated upstream failure"})
        return httpx.Response(200, json=body)

    return httpx.Client(transport=httpx.MockTransport(handler))


def exploding_client(calls: list[str]) -> httpx.Client:
    """A client that records and fails any request: proves no HTTP call was made."""

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        raise AssertionError("HTTP must not be called")

    return httpx.Client(transport=httpx.MockTransport(handler))


Handler = Callable[[httpx.Request], httpx.Response]
