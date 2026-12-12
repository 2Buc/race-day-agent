import os
from datetime import date, timedelta

import pytest

from race_agent.agent import RaceAgent
from race_agent.models import AthleteProfile, DataStatus, Discipline, RaceSpec

pytestmark = [pytest.mark.live, pytest.mark.skipif(os.environ.get("RACE_AGENT_LIVE") != "1", reason="set RACE_AGENT_LIVE=1 to hit Open-Meteo")]


def test_live_lanzarote_swim_tomorrow():
    s = RaceSpec(name="live", discipline=Discipline.OPEN_WATER_SWIM, date=date.today() + timedelta(days=1), lat=28.86, lon=-13.83, distance_km=5, athlete=AthleteProfile(css_s_per_100m=95))
    p = RaceAgent("deterministic").run(s).plan
    assert p.status in (DataStatus.OK, DataStatus.PARTIAL_DATA)
    assert "air_temp_c" in p.conditions_used
