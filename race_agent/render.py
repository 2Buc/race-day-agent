"""Human-readable rendering of a RacePlan. Prints only what the plan contains."""

from __future__ import annotations

from .engine import fmt_dur, fmt_pace
from .models import RacePlan

LABELS = {
    "water_temp_c": ("Water temp", "°C"),
    "wave_height_m": ("Wave height", "m"),
    "wave_period_s": ("Wave period", "s"),
    "swell_height_m": ("Swell", "m"),
    "current_kmh": ("Current", "km/h"),
    "air_temp_c": ("Air temp", "°C"),
    "apparent_temp_c": ("Feels like", "°C"),
    "humidity_pct": ("Humidity", "%"),
    "precip_prob_pct": ("Rain prob.", "%"),
    "precip_mm": ("Rain", "mm/h"),
    "wind_kmh": ("Wind", "km/h"),
    "gust_kmh": ("Gusts", "km/h"),
    "uv_index": ("UV index", ""),
    "cloud_pct": ("Cloud", "%"),
}
ICON = {"critical": "[!!]", "warn": "[! ]", "info": "[i ]"}


def render_plan(plan: RacePlan, briefing: str | None = None) -> str:
    r = plan.race
    swim = r.discipline.is_swim
    out: list[str] = []
    bar = "=" * 72
    out += [bar, f"RACE-DAY PLAN  {r.name}  ({r.discipline.value}, {r.date} {r.start_time})", bar]
    if plan.verified:
        out.append(f"Status: OK - verified against live data fetched {plan.conditions_fetched_at:%Y-%m-%d %H:%M} UTC")
    else:
        out.append(f"Status: {plan.status.value} - UNVERIFIED BASELINE (no conditions invented)")
        out.append(f"Missing: {', '.join(plan.missing_fields) or 'n/a'}")
    gain = f", +{plan.gain_m:.0f} m / -{plan.loss_m:.0f} m" if plan.gain_m or plan.loss_m else ""
    out.append(f"Course: {plan.course_name or plan.course_source} - {plan.distance_km:.2f} km{gain}")
    pace = f"{fmt_pace(plan.avg_pace_s_per_km / 10)}/100 m" if swim else f"{fmt_pace(plan.avg_pace_s_per_km)}/km"
    out.append(f"Estimate: {fmt_dur(plan.estimated_duration_s)}  (avg {pace}; {plan.start_local[-5:]} -> {plan.finish_local[-5:]} local{', ' + plan.timezone if plan.timezone else ''})")
    if briefing:
        out += ["", "Briefing:", briefing.strip()]

    out += ["", "Conditions over race window:"]
    keys = [k for k in LABELS if k in plan.conditions_used]
    if not keys:
        out.append("  not available - nothing shown rather than guessed")
    for k in keys:
        st = plan.conditions_used[k]
        name, unit = LABELS[k]
        val = f"{st.min:g}" if st.min == st.max else f"{st.min:g} to {st.max:g}"
        out.append(f"  {name:<12} {val} {unit}".rstrip())
    for m in plan.missing_fields:
        out.append(f"  {m:<12} MISSING")

    out += ["", "Pacing:"]
    f = plan.factors
    if swim:
        out.append(f"  CSS {fmt_pace(f['css_s_per_100m'])}/100 m -> race {fmt_pace(f['pace_s_per_100m'])}/100 m (wetsuit x{f['wetsuit_factor']}, waves x{f['wave_factor']})")
    else:
        out.append(f"  Threshold {fmt_pace(f['threshold_pace_s_per_km'])}/km -> flat-equivalent {f['flat_equivalent_km']} km, base {fmt_pace(f['base_flat_pace_s_per_km'])}/km, heat x{f['heat_factor']}, surface x{f['surface_factor']}")
    for s in plan.splits:
        p = f"{fmt_pace(s.pace_s_per_km / 10)}/100m" if swim else f"{fmt_pace(s.pace_s_per_km)}/km"
        elev = f" +{s.gain_m:>3.0f}/-{s.loss_m:>3.0f} m" if not swim and (s.gain_m or s.loss_m) else ""
        out.append(f"  {s.label:<14} {p:>10}{elev}  @ {fmt_dur(s.cumulative_s)}" + (f"  <- {s.note}" if s.note else ""))

    fu = plan.fuel
    out += ["", f"Fuel: {fu.carbs_g_per_h:g} g carbs/h | {fu.fluid_ml_per_h:g} ml/h | {fu.sodium_mg_per_h:g} mg Na/h  (totals {fu.total_carbs_g:g} g / {fu.total_fluid_ml:g} ml / {fu.total_sodium_mg:g} mg)"]
    out += [f"  pre: {x}" for x in fu.pre_race] + [f"  {x}" for x in fu.schedule]

    out += ["", "Gear:"]
    out += [f"  [{g.priority:<11}] {g.item} - {g.reason}" for g in plan.gear]
    if plan.flags:
        out += ["", "Flags:"] + [f"  {ICON[x.level]} {x.code}: {x.message}" for x in plan.flags]
    if plan.assumptions:
        out += ["", "Assumptions:"] + [f"  - {a}" for a in plan.assumptions]
    out += ["", "Sources:"] + [f"  - {s}" for s in plan.sources]
    return "\n".join(out)
