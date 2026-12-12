"""Post-generation guardrail: an LLM narrative may only quote numbers that exist in the deterministic plan."""

from __future__ import annotations

import json
import re

from .models import DataStatus, RacePlan

_CLAIM = re.compile(r"(-?\d+(?:\.\d+)?)\s*(°\s?C|ºC|degrees|km/h|kph|m\b|metres|meters|%)", re.IGNORECASE)
_NUM = re.compile(r"-?\d+(?:\.\d+)?")


def _plan_numbers(plan: RacePlan) -> list[float]:
    blob = json.dumps(plan.model_dump(mode="json"), default=str)
    return [float(x) for x in _NUM.findall(blob)]


def verify_narrative(text: str, plan: RacePlan, tol: float = 0.55) -> list[str]:
    """Return violations: unsupported unit-bearing numbers and an unsurfaced non-OK status."""
    violations: list[str] = []
    allowed = _plan_numbers(plan)
    for m in _CLAIM.finditer(text):
        v = float(m.group(1))
        if not any(abs(v - a) <= tol for a in allowed):
            violations.append(f"unsupported claim '{m.group(0)}' (not in tool outputs)")
    if plan.status is not DataStatus.OK and plan.status.value not in text:
        violations.append(f"status {plan.status.value} not surfaced in narrative")
    if not plan.verified and plan.race.discipline.is_swim and "water_temp_c" not in plan.conditions_used:
        if re.search(r"water[^.]{0,30}\d+(\.\d+)?\s*°", text, re.IGNORECASE):
            violations.append("water temperature stated although it is unavailable")
    return violations


def deterministic_briefing(plan: RacePlan) -> str:
    from .engine import fmt_dur

    lines = []
    if plan.verified:
        lines.append(f"Verified with live Open-Meteo data. Target {fmt_dur(plan.estimated_duration_s)}.")
    else:
        lines.append(f"{plan.status.value}: baseline only, target {fmt_dur(plan.estimated_duration_s)}. Missing {', '.join(plan.missing_fields)}; re-run when data is live.")
    crit = [f for f in plan.flags if f.level == "critical" and f.code != "UNVERIFIED_BASELINE"]
    warn = [f for f in plan.flags if f.level == "warn"]
    for f in (crit + warn)[:3]:
        lines.append(f"{f.code}: {f.message}")
    musts = [g.item for g in plan.gear if g.priority == "must"][:4]
    if musts:
        lines.append("Must-pack: " + "; ".join(musts) + ".")
    lines.append(f"Fuel {plan.fuel.carbs_g_per_h:g} g carbs/h, {plan.fuel.fluid_ml_per_h:g} ml/h, {plan.fuel.sodium_mg_per_h:g} mg sodium/h.")
    return "\n".join(lines)
