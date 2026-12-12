import json
from datetime import timedelta

import httpx

from race_agent.agent import RaceAgent
from race_agent.engine import build_race_plan
from race_agent.fakes import marine_payload, mock_client, weather_payload
from race_agent.guardrails import verify_narrative
from race_agent.models import AthleteProfile, DataStatus, Discipline, RaceSpec
from race_agent.tools import ToolSession

from .conftest import NOW, TODAY


def swim_spec(days: int) -> RaceSpec:
    return RaceSpec(name="swim", discipline=Discipline.OPEN_WATER_SWIM, date=TODAY + timedelta(days=days), lat=28.86, lon=-13.83, distance_km=5, athlete=AthleteProfile(css_s_per_100m=95))


def test_stale_conditions_are_discarded():
    s = swim_spec(2)
    sess = ToolSession(client=mock_client(weather_payload(s.date), marine_payload(s.date)), today=TODAY, now_fn=lambda: NOW)
    sess.fetch_conditions(s.lat, s.lon, s.date.isoformat(), "09:00", 2, s.discipline.value)
    cond = sess.conditions["conditions_1"]
    p = build_race_plan(s, None, cond, now=NOW + timedelta(hours=9))
    assert p.status is DataStatus.STALE_DATA and not p.verified and p.conditions_used == {}


def test_location_mismatch_discarded():
    s = swim_spec(2)
    sess = ToolSession(client=mock_client(weather_payload(s.date), marine_payload(s.date)), today=TODAY, now_fn=lambda: NOW)
    sess.fetch_conditions(50.0, -5.0, s.date.isoformat(), "09:00", 2, s.discipline.value)
    p = build_race_plan(s, None, sess.conditions["conditions_1"], now=NOW)
    assert any(f.code == "LOCATION_MISMATCH" for f in p.flags) and not p.verified


def test_narrative_verifier_catches_invented_numbers():
    s = swim_spec(45)
    sess = ToolSession(client=mock_client(500, 500), today=TODAY, now_fn=lambda: NOW)
    p = RaceAgent("deterministic", session=sess).run(s).plan
    assert verify_narrative("Expect lovely 19 °C water and 0.4 m waves.", p)
    assert verify_narrative("OUT_OF_HORIZON: water temperature unavailable.", p) == []


def _anthropic_mock(spec: RaceSpec, narrative: str):
    step = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        step["n"] += 1
        if step["n"] == 1:
            assert {t["name"] for t in body["tools"]} == {"parse_gpx", "fetch_conditions", "build_race_plan"}
            return httpx.Response(200, json={"content": [{"type": "tool_use", "id": "t1", "name": "fetch_conditions", "input": {"lat": spec.lat, "lon": spec.lon, "date": spec.date.isoformat(), "duration_hours": 2, "discipline": spec.discipline.value}}], "stop_reason": "tool_use"})
        if step["n"] == 2:
            res = json.loads(body["messages"][-1]["content"][0]["content"])
            return httpx.Response(200, json={"content": [{"type": "tool_use", "id": "t2", "name": "build_race_plan", "input": {"discipline": spec.discipline.value, "date": spec.date.isoformat(), "lat": spec.lat, "lon": spec.lon, "distance_km": 5, "css_per_100m": "1:35", "conditions_id": res["conditions_id"]}}], "stop_reason": "tool_use"})
        return httpx.Response(200, json={"content": [{"type": "text", "text": narrative}], "stop_reason": "end_turn"})

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_anthropic_loop_uses_tools_and_keeps_honest_narrative(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    s = swim_spec(1)
    sess = ToolSession(client=mock_client(weather_payload(s.date), marine_payload(s.date, water=18.0)), today=TODAY, now_fn=lambda: NOW)
    r = RaceAgent("anthropic", session=sess, http=_anthropic_mock(s, "Status OK. Water 18 °C, waves 0.6 m.")).run(s)
    assert [c["tool"] for c in r.tool_calls] == ["fetch_conditions", "build_race_plan"]
    assert r.guardrail_violations == [] and r.briefing.startswith("Status OK")


def test_anthropic_loop_replaces_fabricated_narrative(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    s = swim_spec(1)
    sess = ToolSession(client=mock_client(weather_payload(s.date), marine_payload(s.date, water=18.0)), today=TODAY, now_fn=lambda: NOW)
    r = RaceAgent("anthropic", session=sess, http=_anthropic_mock(s, "Water a balmy 24 °C!")).run(s)
    assert r.guardrail_violations and "24 °C" not in r.briefing


def test_openai_loop(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    s = swim_spec(1)
    step = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        step["n"] += 1
        body = json.loads(req.content)
        if step["n"] == 1:
            return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [{"id": "a", "type": "function", "function": {"name": "fetch_conditions", "arguments": json.dumps({"lat": s.lat, "lon": s.lon, "date": s.date.isoformat(), "discipline": "open_water_swim"})}}]}}]})
        if step["n"] == 2:
            cid = json.loads(body["messages"][-1]["content"])["conditions_id"]
            return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [{"id": "b", "type": "function", "function": {"name": "build_race_plan", "arguments": json.dumps({"discipline": "open_water_swim", "date": s.date.isoformat(), "lat": s.lat, "lon": s.lon, "distance_km": 5, "conditions_id": cid})}}]}}]})
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "Status OK."}}]})

    sess = ToolSession(client=mock_client(weather_payload(s.date), marine_payload(s.date)), today=TODAY, now_fn=lambda: NOW)
    r = RaceAgent("openai", session=sess, http=httpx.Client(transport=httpx.MockTransport(handler))).run(s)
    assert r.plan.verified and r.mode.startswith("openai")


def test_llm_without_plan_falls_back(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    s = swim_spec(1)
    http = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"content": [{"type": "text", "text": "Water is 20 °C, go!"}]})))
    sess = ToolSession(client=mock_client(weather_payload(s.date), marine_payload(s.date)), today=TODAY, now_fn=lambda: NOW)
    r = RaceAgent("anthropic", session=sess, http=http).run(s)
    assert r.mode.endswith("deterministic-fallback") and "Water is 20" not in r.briefing


def test_tool_errors_are_structured():
    sess = ToolSession()
    assert sess.dispatch("parse_gpx", {"path": "/nope.gpx"})["status"] == "TOOL_ERROR"
    assert sess.dispatch("build_race_plan", {"discipline": "road_run", "date": "2026-06-01", "conditions_id": "x", "lat": 1, "lon": 1, "distance_km": 5})["status"] == "TOOL_ERROR"
