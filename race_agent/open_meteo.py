"""Live conditions from the free Open-Meteo Forecast + Marine APIs, with horizon and null-field guardrails."""

from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
from typing import Any

import httpx

from .gpx import haversine_m
from .models import METRIC_FIELDS, Conditions, DataStatus, Discipline, FieldStats, HourlyPoint

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
MARINE_URL = "https://marine-api.open-meteo.com/v1/marine"
WEATHER_HORIZON_DAYS = 14  # Open-Meteo offers up to 16; we stay conservative
MARINE_HORIZON_DAYS = 7
ATTRIBUTION = "Weather & marine data by Open-Meteo.com (CC BY 4.0)"
USER_AGENT = "race-day-agent/0.1 (+https://github.com/2Buc)"

WEATHER_VARS: dict[str, str] = {
    "temperature_2m": "air_temp_c",
    "apparent_temperature": "apparent_temp_c",
    "relative_humidity_2m": "humidity_pct",
    "dew_point_2m": "dew_point_c",
    "precipitation_probability": "precip_prob_pct",
    "precipitation": "precip_mm",
    "wind_speed_10m": "wind_kmh",
    "wind_gusts_10m": "gust_kmh",
    "wind_direction_10m": "wind_dir_deg",
    "uv_index": "uv_index",
    "cloud_cover": "cloud_pct",
}
MARINE_VARS: dict[str, str] = {
    "sea_surface_temperature": "water_temp_c",
    "wave_height": "wave_height_m",
    "wave_period": "wave_period_s",
    "swell_wave_height": "swell_height_m",
    "ocean_current_velocity": "current_kmh",
}
REQUIRED: dict[Discipline, tuple[str, ...]] = {
    Discipline.OPEN_WATER_SWIM: ("water_temp_c", "wave_height_m", "air_temp_c", "wind_kmh"),
    Discipline.TRAIL_RUN: ("air_temp_c", "apparent_temp_c", "humidity_pct", "precip_prob_pct", "wind_kmh", "gust_kmh"),
    Discipline.ROAD_RUN: ("air_temp_c", "apparent_temp_c", "humidity_pct", "precip_prob_pct", "wind_kmh", "gust_kmh"),
}


class OpenMeteoError(RuntimeError):
    pass


def required_fields(discipline: Discipline) -> list[str]:
    return list(REQUIRED[discipline])


def parse_hhmm(value: str) -> time:
    h, m = value.split(":")
    return time(int(h), int(m))


def race_window(race_date: date, start_time: str, duration_hours: float) -> tuple[datetime, datetime]:
    start = datetime.combine(race_date, parse_hhmm(start_time))
    return start, start + timedelta(hours=max(duration_hours, 0.0))


def _window_bounds(start: datetime, end: datetime) -> tuple[datetime, datetime]:
    lo = start.replace(minute=0, second=0, microsecond=0)
    hi = end.replace(minute=0, second=0, microsecond=0)
    if hi < end:
        hi += timedelta(hours=1)
    return lo, hi


def summarize(hourly: list[HourlyPoint], start: datetime, end: datetime) -> dict[str, FieldStats]:
    """Min/max/mean of every metric over the hours that cover [start, end]."""
    lo, hi = _window_bounds(start, end)
    rows = [h for h in hourly if lo <= datetime.fromisoformat(h.time) <= hi]
    out: dict[str, FieldStats] = {}
    for field in METRIC_FIELDS:
        vals = [getattr(r, field) for r in rows]
        present = [v for v in vals if v is not None]
        out[field] = FieldStats(
            min=round(min(present), 2) if present else None,
            max=round(max(present), 2) if present else None,
            mean=round(sum(present) / len(present), 2) if present else None,
            n_hours=len(rows),
            n_null=len(vals) - len(present),
        )
    return out


def assess_missing(summary: dict[str, FieldStats], required: list[str]) -> list[str]:
    missing = []
    for field in required:
        st = summary.get(field)
        if st is None or not st.available:
            missing.append(field)
        elif st.n_null:
            missing.append(f"{field} ({st.n_null}/{st.n_hours} h null)")
    return missing


def _get_json(client: httpx.Client, url: str, params: dict[str, Any]) -> dict[str, Any]:
    resp = client.get(url, params=params)
    if resp.status_code != 200:
        try:
            reason = resp.json().get("reason")
        except ValueError:
            reason = resp.text[:200]
        raise OpenMeteoError(f"HTTP {resp.status_code}: {reason}")
    data = resp.json()
    if not isinstance(data, dict) or data.get("error"):
        raise OpenMeteoError(str(data.get("reason") if isinstance(data, dict) else "unexpected payload"))
    return data


def normalize(weather: dict[str, Any] | None, marine: dict[str, Any] | None) -> tuple[list[HourlyPoint], str | None]:
    """Merge Forecast + Marine hourly arrays into HourlyPoint rows keyed by local time."""
    rows: dict[str, dict[str, float | None]] = {}
    for raw, mapping in ((weather, WEATHER_VARS), (marine, MARINE_VARS)):
        if not raw:
            continue
        hourly = raw.get("hourly") or {}
        times = hourly.get("time") or []
        for api_name, field in mapping.items():
            series = hourly.get(api_name)
            for i, t in enumerate(times):
                row = rows.setdefault(t, {})
                v = series[i] if isinstance(series, list) and i < len(series) else None
                row[field] = float(v) if isinstance(v, (int, float)) else None
    tz = (weather or {}).get("timezone") or (marine or {}).get("timezone")
    return [HourlyPoint(time=t, **vals) for t, vals in sorted(rows.items())], tz


def fetch_conditions(
    lat: float,
    lon: float,
    race_date: date,
    start_time: str = "09:00",
    duration_hours: float = 3.0,
    discipline: Discipline = Discipline.TRAIL_RUN,
    *,
    today: date | None = None,
    now: datetime | None = None,
    client: httpx.Client | None = None,
    timeout_s: float = 10.0,
) -> Conditions:
    """Fetch and normalise race-window conditions. Never invents values: unknown stays None."""
    today = today or date.today()
    now = now or datetime.now(timezone.utc)
    start, end = race_window(race_date, start_time, duration_hours)
    days_ahead = (race_date - today).days
    end_days_ahead = (end.date() - today).days
    required = required_fields(discipline)
    weather_in = days_ahead >= 0 and end_days_ahead <= WEATHER_HORIZON_DAYS
    marine_in = days_ahead >= 0 and end_days_ahead <= MARINE_HORIZON_DAYS
    errors: list[str] = []
    notes: list[str] = []
    sources: list[str] = []
    weather_raw: dict[str, Any] | None = None
    marine_raw: dict[str, Any] | None = None

    if days_ahead < 0:
        notes.append("Race date is in the past; forecast APIs do not cover it (use an archive source).")
    common = {
        "latitude": lat,
        "longitude": lon,
        "timezone": "auto",
        "start_date": race_date.isoformat(),
        "end_date": end.date().isoformat(),
    }
    own = client is None
    http = client or httpx.Client(timeout=timeout_s, headers={"User-Agent": USER_AGENT})
    try:
        if weather_in:
            try:
                weather_raw = _get_json(http, FORECAST_URL, {**common, "hourly": ",".join(WEATHER_VARS), "daily": "sunrise,sunset", "wind_speed_unit": "kmh"})
                sources.append(f"Open-Meteo Forecast API ({FORECAST_URL})")
            except (httpx.HTTPError, OpenMeteoError, ValueError) as exc:
                errors.append(f"forecast API failed: {exc}")
        elif days_ahead >= 0:
            notes.append(f"Weather forecast horizon is {WEATHER_HORIZON_DAYS} days; race window ends {end_days_ahead} days ahead.")
        if discipline.is_swim:
            if marine_in:
                try:
                    marine_raw = _get_json(http, MARINE_URL, {**common, "hourly": ",".join(MARINE_VARS)})
                    sources.append(f"Open-Meteo Marine API ({MARINE_URL})")
                except (httpx.HTTPError, OpenMeteoError, ValueError) as exc:
                    errors.append(f"marine API failed: {exc}")
            elif days_ahead >= 0:
                notes.append(f"Marine forecast horizon is {MARINE_HORIZON_DAYS} days; race window ends {end_days_ahead} days ahead.")
    finally:
        if own:
            http.close()

    hourly, tz = normalize(weather_raw, marine_raw)
    if marine_raw and "latitude" in marine_raw:
        d_km = haversine_m(lat, lon, marine_raw["latitude"], marine_raw["longitude"]) / 1000
        if d_km > 3:
            notes.append(f"Nearest marine grid cell is {d_km:.1f} km from the venue; treat sea values as offshore indications.")
    sunrise = sunset = None
    daily = (weather_raw or {}).get("daily") or {}
    if race_date.isoformat() in (daily.get("time") or []):
        i = daily["time"].index(race_date.isoformat())
        sunrise, sunset = (daily.get("sunrise") or [None])[i], (daily.get("sunset") or [None])[i]

    summary = summarize(hourly, start, end)
    missing = assess_missing(summary, required)
    if not weather_in or (discipline.is_swim and not marine_in):
        status = DataStatus.OUT_OF_HORIZON
    elif missing or errors:
        status = DataStatus.PARTIAL_DATA
    else:
        status = DataStatus.OK
    if sources:
        sources.append(ATTRIBUTION)
    return Conditions(
        status=status,
        verified=status is DataStatus.OK,
        discipline=discipline,
        lat=lat,
        lon=lon,
        date=race_date,
        start_time=start_time,
        duration_hours=duration_hours,
        timezone=tz,
        fetched_at=now,
        days_ahead=days_ahead,
        horizon_days={"weather": WEATHER_HORIZON_DAYS, "marine": MARINE_HORIZON_DAYS},
        required_fields=required,
        missing_fields=missing,
        errors=errors,
        notes=notes,
        sources=sources,
        sunrise=sunrise,
        sunset=sunset,
        window_start=start.isoformat(timespec="minutes"),
        window_end=end.isoformat(timespec="minutes"),
        summary=summary,
        hourly=hourly,
    )
