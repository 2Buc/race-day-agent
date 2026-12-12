from datetime import timedelta

import pytest

from race_agent.engine import build_race_plan, flat_race_pace, grade_factor, heat_factor, water_category
from race_agent.fakes import marine_payload, mock_client, weather_payload
from race_agent.gpx import parse_gpx
from race_agent.models import AthleteProfile, DataStatus, Discipline, RaceSpec
from race_agent.open_meteo import fetch_conditions

from .conftest import NOW, TODAY


def spec(disc, d, **kw):
    ath = kw.pop("athlete", AthleteProfile(threshold_pace_s_per_km=264, css_s_per_100m=95))
    return RaceSpec(name="t", discipline=disc, date=d, lat=51.25, lon=-0.33, athlete=ath, **kw)


def cond(disc, d, w=None, m=None):
    return fetch_conditions(51.25, -0.33, d, "09:00", 4, disc, today=TODAY, now=NOW, client=mock_client(w or weather_payload(d), m))


def test_grade_factor_shape():
    assert grade_factor(0) == pytest.approx(1.0)
    assert grade_factor(0.10) > 1.5 and grade_factor(0.20) > grade_factor(0.10)
    assert grade_factor(-0.05) == pytest.approx(0.85)  # downhill benefit capped
    assert grade_factor(-0.25) > grade_factor(-0.10)  # steep descents cost again


def test_riegel_and_heat():
    assert flat_race_pace(264, 3600 / 264) == pytest.approx(264)
    assert flat_race_pace(264, 42.195) > flat_race_pace(264, 10)
    assert heat_factor(None, None) == 1.0 and heat_factor(15, 50) == 1.0
    assert heat_factor(30, 80) == pytest.approx(1.07)


@pytest.mark.parametrize("t,cat", [(11, "extreme_cold"), (13, "cold"), (15, "cool"), (17.5, "mild"), (20, "temperate"), (22, "warm"), (25, "hot")])
def test_water_categories(t, cat):
    assert water_category(t) == cat


def test_road_run_marathon_cool_day():
    d = TODAY + timedelta(days=2)
    p = build_race_plan(spec(Discipline.ROAD_RUN, d, distance_km=42.195), None, cond(Discipline.ROAD_RUN, d, weather_payload(d, air=10)), now=NOW)
    assert p.status is DataStatus.OK and p.verified
    assert 3 * 3600 < p.estimated_duration_s < 3.5 * 3600
    assert p.fuel.carbs_g_per_h == 90 and p.fuel.sodium_mg_per_l == 500
    assert len(p.splits) == 43  # 42 x 1 km + 195 m


def test_trail_grade_adjusted_pacing(sample_gpx):
    d = TODAY + timedelta(days=2)
    course = parse_gpx(sample_gpx)
    p = build_race_plan(spec(Discipline.TRAIL_RUN, d), course, cond(Discipline.TRAIL_RUN, d), now=NOW)
    steepest_up = max(p.splits, key=lambda s: s.gain_m - s.loss_m)
    steepest_down = min(p.splits, key=lambda s: s.gain_m - s.loss_m)
    assert steepest_up.pace_s_per_km > steepest_down.pace_s_per_km
    assert p.factors["flat_equivalent_km"] > course.distance_km
    assert any(g.item.startswith("Lugged") for g in p.gear)


def test_swim_pacing_wetsuit_and_waves():
    d = TODAY + timedelta(days=2)
    calm = build_race_plan(spec(Discipline.OPEN_WATER_SWIM, d, distance_km=3.8), None, cond(Discipline.OPEN_WATER_SWIM, d, None, marine_payload(d, water=17, wave=0.3)), now=NOW)
    rough = build_race_plan(spec(Discipline.OPEN_WATER_SWIM, d, distance_km=3.8), None, cond(Discipline.OPEN_WATER_SWIM, d, None, marine_payload(d, water=22, wave=1.3)), now=NOW)
    assert calm.factors["wetsuit_factor"] == 0.95 and rough.factors["wetsuit_factor"] == 1.0
    assert rough.estimated_duration_s > calm.estimated_duration_s
    assert any(f.code == "CHOPPY_WATER" for f in rough.flags)


def test_swim_feed_schedule_long_vs_short():
    d = TODAY + timedelta(days=2)
    long = build_race_plan(spec(Discipline.OPEN_WATER_SWIM, d, distance_km=10), None, cond(Discipline.OPEN_WATER_SWIM, d, None, marine_payload(d, water=15)), now=NOW)
    short = build_race_plan(spec(Discipline.OPEN_WATER_SWIM, d, distance_km=1.5), None, cond(Discipline.OPEN_WATER_SWIM, d, None, marine_payload(d, water=15)), now=NOW)
    assert len(long.fuel.schedule) >= 4 and "warm" in long.fuel.schedule[0]
    assert short.fuel.schedule[0].startswith("No feeds")


def test_sweat_rate_override():
    d = TODAY + timedelta(days=2)
    ath = AthleteProfile(threshold_pace_s_per_km=264, sweat_rate_ml_per_h=1100)
    p = build_race_plan(spec(Discipline.ROAD_RUN, d, distance_km=21.1, athlete=ath), None, cond(Discipline.ROAD_RUN, d), now=NOW)
    assert p.fuel.fluid_ml_per_h == 880
