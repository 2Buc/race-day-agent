"""Tool-calling agent loop (Anthropic / OpenAI over raw HTTP) plus a zero-key deterministic orchestrator.

Both paths call the SAME ToolSession tools. The final plan always comes from build_race_plan, and any
LLM narrative passes verify_narrative() before it is shown.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Literal

import httpx

from .engine import estimate_duration_s
from .guardrails import deterministic_briefing, verify_narrative
from .models import AthleteProfile, RacePlan, RaceSpec
from .gpx import flat_course
from .tools import TOOL_SPECS, ToolSession, to_json

Provider = Literal["anthropic", "openai", "deterministic"]
DEFAULT_MODELS = {"anthropic": "claude-sonnet-4-5", "openai": "gpt-4.1"}
ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
OPENAI_URL = "https://api.openai.com/v1/chat/completions"

SYSTEM_PROMPT = """You are a race-day planning agent for endurance athletes.
Contract:
1. If a GPX path is given call parse_gpx first. Then call fetch_conditions for the venue, date and start time.
2. Call build_race_plan with the course_id and conditions_id. Never compute pacing, fuel or gear yourself.
3. Then write a briefing of at most 120 words: lead with the data status; if it is not OK, say so explicitly
   (use the exact status string, e.g. OUT_OF_HORIZON) and list missing fields.
4. NEVER state a temperature, wave height, wind speed or any other number that is not present in tool outputs.
   If a value is null or missing, say it is unavailable. Do not estimate climatology or "typical" conditions."""


@dataclass
class AgentResult:
    plan: RacePlan
    briefing: str
    mode: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    guardrail_violations: list[str] = field(default_factory=list)


def pick_provider(requested: str | None = None) -> Provider:
    if requested in ("anthropic", "openai", "deterministic"):
        return requested  # type: ignore[return-value]
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "anthropic"
    if os.environ.get("OPENAI_API_KEY"):
        return "openai"
    return "deterministic"


def _spec_args(spec: RaceSpec, gpx_path: str | None) -> dict[str, Any]:
    a = spec.athlete
    args: dict[str, Any] = {
        "name": spec.name,
        "discipline": spec.discipline.value,
        "date": spec.date.isoformat(),
        "start_time": spec.start_time,
        "lat": spec.lat,
        "lon": spec.lon,
        "wetsuit_allowed": spec.wetsuit_allowed,
        "body_mass_kg": a.body_mass_kg,
        "carb_tolerance_g_per_h": a.carb_tolerance_g_per_h,
    }
    if spec.distance_km:
        args["distance_km"] = spec.distance_km
    if a.threshold_pace_s_per_km:
        args["threshold_pace"] = a.threshold_pace_s_per_km
    if a.css_s_per_100m:
        args["css_per_100m"] = a.css_s_per_100m
    if a.sweat_rate_ml_per_h:
        args["sweat_rate_ml_per_h"] = a.sweat_rate_ml_per_h
    if gpx_path:
        args["gpx_path"] = gpx_path
    return args


class RaceAgent:
    def __init__(self, provider: Provider = "deterministic", *, model: str | None = None, session: ToolSession | None = None, http: httpx.Client | None = None, max_steps: int = 8) -> None:
        self.provider = provider
        self.model = model or os.environ.get("RACE_AGENT_MODEL") or DEFAULT_MODELS.get(provider, "")
        self.session = session or ToolSession()
        self.http = http
        self.max_steps = max_steps
        self.calls: list[dict[str, Any]] = []

    def _call(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        result = self.session.dispatch(name, args)
        self.calls.append({"tool": name, "args": {k: v for k, v in args.items() if k != "gpx_xml"}, "status": result.get("status")})
        return result

    # -- deterministic orchestration ---------------------------------------------------
    def run_deterministic(self, spec: RaceSpec, gpx_path: str | None = None) -> AgentResult:
        args = _spec_args(spec, gpx_path)
        course = None
        if gpx_path:
            res = self._call("parse_gpx", {"path": gpx_path})
            if res.get("status") == "TOOL_ERROR":
                raise ValueError(res["error"])
            args["course_id"] = res["course_id"]
            args.pop("gpx_path", None)
            course = self.session.courses[res["course_id"]]
        course = course or flat_course(spec.distance_km or 1.0)
        hours = estimate_duration_s(spec, course) / 3600 * 1.15 + 0.5
        cond = self._call("fetch_conditions", {"lat": spec.lat, "lon": spec.lon, "date": spec.date.isoformat(), "start_time": spec.start_time, "duration_hours": round(hours, 2), "discipline": spec.discipline.value})
        args["conditions_id"] = cond["conditions_id"]
        plan_json = self._call("build_race_plan", args)
        if plan_json.get("status") == "TOOL_ERROR":
            raise ValueError(plan_json["error"])
        plan = RacePlan.model_validate(plan_json)
        return AgentResult(plan=plan, briefing=deterministic_briefing(plan), mode="deterministic", tool_calls=self.calls)

    # -- LLM loop ---------------------------------------------------------------------
    def run(self, spec: RaceSpec, gpx_path: str | None = None) -> AgentResult:
        if self.provider == "deterministic":
            return self.run_deterministic(spec, gpx_path)
        user = "Plan this race. Inputs (JSON): " + to_json(_spec_args(spec, gpx_path))
        own = self.http is None
        http = self.http or httpx.Client(timeout=60)
        try:
            text = self._anthropic_loop(http, user) if self.provider == "anthropic" else self._openai_loop(http, user)
        finally:
            if own:
                http.close()
        if not self.session.plans:  # guardrail: the plan must come from the deterministic tool
            det = self.run_deterministic(spec, gpx_path)
            det.mode = f"{self.provider}+deterministic-fallback"
            det.guardrail_violations.append("LLM finished without calling build_race_plan; deterministic pipeline used")
            return det
        plan = self.session.plans[-1]
        violations = verify_narrative(text, plan)
        briefing = text if not violations else deterministic_briefing(plan)
        return AgentResult(plan=plan, briefing=briefing, mode=f"{self.provider}:{self.model}", tool_calls=self.calls, guardrail_violations=violations)

    def _anthropic_loop(self, http: httpx.Client, user: str) -> str:
        key = os.environ.get("ANTHROPIC_API_KEY", "")
        messages: list[dict[str, Any]] = [{"role": "user", "content": user}]
        for _ in range(self.max_steps):
            r = http.post(ANTHROPIC_URL, headers={"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"}, json={"model": self.model, "max_tokens": 1500, "system": SYSTEM_PROMPT, "tools": TOOL_SPECS, "messages": messages})
            r.raise_for_status()
            data = r.json()
            content = data.get("content", [])
            messages.append({"role": "assistant", "content": content})
            uses = [b for b in content if b.get("type") == "tool_use"]
            if not uses:
                return "\n".join(b.get("text", "") for b in content if b.get("type") == "text")
            results = [{"type": "tool_result", "tool_use_id": b["id"], "content": to_json(self._call(b["name"], b.get("input") or {}))} for b in uses]
            messages.append({"role": "user", "content": results})
        return ""

    def _openai_loop(self, http: httpx.Client, user: str) -> str:
        key = os.environ.get("OPENAI_API_KEY", "")
        tools = [{"type": "function", "function": {"name": t["name"], "description": t["description"], "parameters": t["input_schema"]}} for t in TOOL_SPECS]
        messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
        for _ in range(self.max_steps):
            r = http.post(OPENAI_URL, headers={"authorization": f"Bearer {key}"}, json={"model": self.model, "messages": messages, "tools": tools})
            r.raise_for_status()
            msg = r.json()["choices"][0]["message"]
            messages.append(msg)
            calls = msg.get("tool_calls") or []
            if not calls:
                return msg.get("content") or ""
            for c in calls:
                args = json.loads(c["function"].get("arguments") or "{}")
                messages.append({"role": "tool", "tool_call_id": c["id"], "content": to_json(self._call(c["function"]["name"], args))})
        return ""
