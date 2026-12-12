from datetime import date, datetime, timedelta

import pytest

from race_agent.fakes import exploding_client, marine_payload, mock_client, weather_payload
from race_agent.models import DataStatus, Discipline, HourlyPoint
from race_agent.open_meteo import normalize, summarize, fetch_conditions

from .conftest import NOW, TODAY


def test_normalize_merges_weather_and_marine():
    d = TODAY
    rows, tz = normalize(weather_payload(d, air=12), marine_payload(d, water=14.5))
    assert tz == "Europe/London" and len(rows) == 24
    assert rows[9].air_temp_c == 12 and rows[9].water_temp_c == 14.5 and rows[9].wind_kmh == 12


def test_normalize_keeps_nulls_as_none():
    rows, _ = normalize(weather_payload(TODAY, nulls=("uv_index",)), None)
    assert all(r.uv_index is None for r in rows) and all(r.water_temp_c is None for r in rows)


def test_summarize_window_only():
    rows = [HourlyPoint(time=f"2026-06-01T{h:02d}:00", air_temp_c=float(h)) for h in range(24)]
    s = summarize(rows, datetime(2026, 6, 1, 9, 30), datetime(2026, 6, 1, 11, 10))
    assert s["air_temp_c"].min == 9 and s["air_temp_c"].max == 12 and s["air_temp_c"].n_hours == 4


def test_fetch_ok_requests_expected_params():
    calls: list[str] = []
    d = TODAY + timedelta(days=1)
    c = fetch_conditions(28.86, -13.83, d, "09:00", 2, Discipline.OPEN_WATER_SWIM, today=TODAY, now=NOW, client=mock_client(weather_payload(d), marine_payload(d, lat=28.86, lon=-13.83), calls))
    assert c.status is DataStatus.OK and c.verified and not c.missing_fields
    assert len(calls) == 2 and any("marine" in u for u in calls)
    assert "timezone=auto" in calls[0] and f"start_date={d}" in calls[0]
    assert c.sunrise.endswith("07:50")


def test_marine_not_called_for_runs():
    calls: list[str] = []
    d = TODAY + timedelta(days=1)
    fetch_conditions(51.25, -0.33, d, "09:00", 3, Discipline.TRAIL_RUN, today=TODAY, now=NOW, client=mock_client(weather_payload(d), 500, calls))
    assert len(calls) == 1 and "marine" not in calls[0]


def test_out_of_horizon_makes_no_http_calls():
    calls: list[str] = []
    c = fetch_conditions(51.25, -0.33, TODAY + timedelta(days=45), "09:00", 3, Discipline.ROAD_RUN, today=TODAY, now=NOW, client=exploding_client(calls))
    assert calls == [] and c.status is DataStatus.OUT_OF_HORIZON
    assert all(not s.available for s in c.summary.values())


def test_network_error_is_partial():
    d = TODAY + timedelta(days=1)
    c = fetch_conditions(51.25, -0.33, d, "09:00", 3, Discipline.ROAD_RUN, today=TODAY, now=NOW, client=mock_client(None))
    assert c.status is DataStatus.PARTIAL_DATA and "air_temp_c" in c.missing_fields and c.errors
