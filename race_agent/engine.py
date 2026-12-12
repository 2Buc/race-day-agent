"""Deterministic pacing, fuelling and gear engine. Pure functions: no I/O, no LLM."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from .gpx import flat_course, haversine_m
from .models import (
    Conditions,
    Course,
    DataStatus,
    FieldStats,
    Flag,
    FuelPlan,
    GearItem,
    RacePlan,
    RaceSpec,
    Split,
)
from .open_meteo import assess_missing, race_window, required_fields, summarize

TRAIL_SURFACE_FACTOR = 1.06
HEAT_THRESHOLD_C = 15.0
HEAT_SLOWDOWN_PER_C = 0.004
RIEGEL_PACE_EXPONENT = 0.06  # Riegel time exponent 1.06
SWIM_DISTANCE_EXPONENT = 0.05
WETSUIT_SPEED_FACTOR = 0.95
WAVE_SLOWDOWN_PER_M = 0.06
DEFAULT_MAX_AGE_HOURS = 6.0
MAX_LOCATION_DRIFT_KM = 25.0
DEFAULT_THRESHOLD_PACE = 300.0  # 5:00/km when the athlete gives none
DEFAULT_CSS = 110.0  # 1:50/100 m when the athlete gives none
WT_WETSUIT_MANDATORY_MAX_C = 15.9  # World Triathlon age-group rule
WT_WETSUIT_FORBIDDEN_MIN_C = 24.6


# --------------------------------------------------------------------------- pacing maths


def minetti_cost(grade: float) -> float:
    """Energy cost of running (J/kg/m) vs grade, Minetti et al. 2002."""
    g = max(-0.45, min(0.45, grade))
    return 155.4 * g**5 - 30.4 * g**4 - 43.3 * g**3 + 46.3 * g**2 + 19.5 * g + 3.6


def grade_factor(grade: float) -> float:
    """Pace multiplier vs flat. Minetti uphill; downhill benefit capped at 15%, braking penalty below -10%."""
    if grade >= 0:
        return minetti_cost(grade) / 3.6
    if grade >= -0.10:
        return max(minetti_cost(grade) / 3.6, 0.85)
    return 0.85 + (min(-grade, 0.45) - 0.10) * 2.0


def heat_factor(apparent_c: float | None, humidity_pct: float | None) -> float:
    if apparent_c is None:
        return 1.0
    f = 1.0 + max(0.0, apparent_c - HEAT_THRESHOLD_C) * HEAT_SLOWDOWN_PER_C
    if humidity_pct is not None and humidity_pct > 70 and apparent_c > 20:
        f += 0.01
    return round(f, 4)


def flat_race_pace(threshold_s_per_km: float, distance_km: float) -> float:
    """Riegel-style race pace from threshold (~1 h race) pace."""
    one_hour_km = 3600.0 / threshold_s_per_km
    return threshold_s_per_km * (distance_km / one_hour_km) ** RIEGEL_PACE_EXPONENT


def segment_effort(course: Course, start_km: float, end_km: float, step_m: float = 100.0) -> float:
    """Distance-weighted grade factor over a segment using the smoothed profile at 100 m steps."""
    if not course.profile:
        return 1.0
    xs = [p[0] for p in course.profile]
    ys = [p[1] for p in course.profile]

    def ele(d: float) -> float:
        import bisect

        if d <= xs[0]:
            return ys[0]
        if d >= xs[-1]:
            return ys[-1]
        i = bisect.bisect_right(xs, d)
        return ys[i - 1] + (ys[i] - ys[i - 1]) * (d - xs[i - 1]) / (xs[i] - xs[i - 1])

    s, e = start_km * 1000, end_km * 1000
    total, weighted, d = 0.0, 0.0, s
    while d < e - 1e-6:
        nxt = min(d + step_m, e)
        length = nxt - d
        g = (ele(nxt) - ele(d)) / length if length > 0 else 0.0
        weighted += length * grade_factor(g)
        total += length
        d = nxt
    return weighted / total if total else 1.0


def water_category(t: float) -> str:
    if t < 12:
        return "extreme_cold"
    if t < 14:
        return "cold"
    if t < 16:
        return "cool"
    if t < 19:
        return "mild"
    if t < 21:
        return "temperate"
    if t < WT_WETSUIT_FORBIDDEN_MIN_C:
        return "warm"
    return "hot"


def fmt_pace(s: float) -> str:
    s = int(round(s))
    return f"{s // 60}:{s % 60:02d}"


def fmt_dur(s: float) -> str:
    s = int(round(s))
    return f"{s // 3600}:{(s % 3600) // 60:02d}:{s % 60:02d}"


def _stat(summary: dict[str, FieldStats] | None, field: str, agg: str) -> float | None:
    if not summary:
        return None
    st = summary.get(field)
    if st is None or not st.available:
        return None
    return getattr(st, agg)


# --------------------------------------------------------------------------- guardrail gate


def _gate(conditions: Conditions | None, spec: RaceSpec, now: datetime, max_age_hours: float, flags: list[Flag]) -> tuple[DataStatus, Conditions | None, list[str]]:
    required = required_fields(spec.discipline)
    if conditions is None:
        flags.append(Flag(level="warn", code="NO_CONDITIONS", message="No conditions were supplied; plan uses condition-neutral baselines."))
        return DataStatus.PARTIAL_DATA, None, required
    if conditions.date != spec.date:
        flags.append(Flag(level="critical", code="DATE_MISMATCH", message=f"Conditions are for {conditions.date}, race is {spec.date}; discarded."))
        return DataStatus.PARTIAL_DATA, None, required
    drift = haversine_m(conditions.lat, conditions.lon, spec.lat, spec.lon) / 1000
    if drift > MAX_LOCATION_DRIFT_KM:
        flags.append(Flag(level="critical", code="LOCATION_MISMATCH", message=f"Conditions are {drift:.0f} km from the venue; discarded."))
        return DataStatus.PARTIAL_DATA, None, required
    age_h = (now - conditions.fetched_at).total_seconds() / 3600
    if conditions.status is not DataStatus.OUT_OF_HORIZON and age_h > max_age_hours:
        flags.append(
            Flag(
                level="critical",
                code="STALE_DATA",
                message=f"Conditions were fetched {age_h:.1f} h ago (limit {max_age_hours:g} h); discarded rather than reused. Re-fetch before race day.",
            )
        )
        return DataStatus.STALE_DATA, None, required
    usable = conditions if conditions.hourly else None
    return conditions.status, usable, list(conditions.missing_fields) if usable is None else []


# --------------------------------------------------------------------------- pacing


def _pacing(spec: RaceSpec, course: Course, summary: dict[str, FieldStats] | None) -> tuple[list[Split], float, dict[str, float]]:
    factors: dict[str, float] = {}
    splits: list[Split] = []
    cum = 0.0
    if spec.discipline.is_swim:
        css = spec.athlete.css_s_per_100m or DEFAULT_CSS
        water_min = _stat(summary, "water_temp_c", "min")
        wave_max = _stat(summary, "wave_height_m", "max")
        wetsuit = spec.wetsuit_allowed and water_min is not None and water_min < 21.0
        f_wet = WETSUIT_SPEED_FACTOR if wetsuit else 1.0
        f_wave = 1.0 + WAVE_SLOWDOWN_PER_M * max(0.0, wave_max - 0.5) if wave_max is not None else 1.0
        pace100 = css * (course.distance_km / 1.5) ** SWIM_DISTANCE_EXPONENT * f_wet * f_wave
        factors.update(css_s_per_100m=css, wetsuit_factor=f_wet, wave_factor=round(f_wave, 4), pace_s_per_100m=round(pace100, 1))
        for seg in course.segments:
            t = pace100 * 10 * seg.distance_km
            cum += t
            splits.append(Split(index=seg.index, label=f"{seg.start_km:g}-{seg.end_km:g} km", distance_km=seg.distance_km, pace_s_per_km=round(pace100 * 10, 1), split_s=round(t, 1), cumulative_s=round(cum, 1)))
        return splits, cum, factors

    thr = spec.athlete.threshold_pace_s_per_km or DEFAULT_THRESHOLD_PACE
    app = _stat(summary, "apparent_temp_c", "max")
    if app is None:
        app = _stat(summary, "air_temp_c", "max")
    f_heat = heat_factor(app, _stat(summary, "humidity_pct", "mean"))
    surface = TRAIL_SURFACE_FACTOR if spec.discipline.value == "trail_run" else 1.0
    efforts = [segment_effort(course, s.start_km, s.end_km) for s in course.segments]
    d_eq = sum(s.distance_km * e * surface for s, e in zip(course.segments, efforts))
    base = flat_race_pace(thr, d_eq)
    factors.update(threshold_pace_s_per_km=thr, heat_factor=f_heat, surface_factor=surface, flat_equivalent_km=round(d_eq, 2), base_flat_pace_s_per_km=round(base, 1))
    for seg, eff in zip(course.segments, efforts):
        pace = base * eff * surface * f_heat
        t = pace * seg.distance_km
        cum += t
        grade = seg.net_grade * 100
        note = None
        if eff >= 1.5:
            note = "steep climb: power-hike, keep HR in check"
        elif eff >= 1.2:
            note = "climb: run easy, short steps"
        elif seg.loss_m / max(seg.distance_km, 1e-6) >= 80:
            note = "steep descent: stay controlled, save quads"
        splits.append(Split(index=seg.index, label=f"km {seg.start_km:g}-{seg.end_km:g}", distance_km=seg.distance_km, gain_m=seg.gain_m, loss_m=seg.loss_m, grade_pct=round(grade, 1), effort_factor=round(eff, 3), pace_s_per_km=round(pace, 1), split_s=round(t, 1), cumulative_s=round(cum, 1), note=note))
    return splits, cum, factors


# --------------------------------------------------------------------------- fuelling


def _carbs_per_h(hours: float, tolerance: float) -> float:
    if hours < 1.0:
        c = 0.0
    elif hours < 1.25:
        c = 30.0
    elif hours < 2.5:
        c = 60.0
    else:
        c = 90.0
    return min(c, tolerance)


def _fuel(spec: RaceSpec, duration_s: float, summary: dict[str, FieldStats] | None, assumptions: list[str]) -> FuelPlan:
    hours = duration_s / 3600
    carbs = _carbs_per_h(hours, spec.athlete.carb_tolerance_g_per_h)
    rationale = [f"Carbs {carbs:g} g/h for a {hours:.1f} h effort (0 under 1 h, 30 to 1.25 h, 60 to 2.5 h, up to 90 beyond, capped at gut tolerance)."]
    swim = spec.discipline.is_swim
    if swim:
        water = _stat(summary, "water_temp_c", "mean")
        if water is None:
            fluid, conc = 250.0, 500.0
            assumptions.append("Swim fluid/sodium use a temperature-neutral baseline (250 ml/h, 500 mg/L) because water temperature is unavailable.")
        else:
            fluid = min(600.0, max(150.0, 250.0 + 25.0 * max(0.0, water - 18.0)))
            conc = 700.0 if water >= 21 else 500.0
            rationale.append(f"Swim fluid {fluid:.0f} ml/h from water temperature {water:.1f} °C.")
    else:
        app = _stat(summary, "apparent_temp_c", "mean")
        if app is None:
            app = _stat(summary, "air_temp_c", "mean")
        hum = _stat(summary, "humidity_pct", "mean")
        if app is None:
            fluid, conc = 500.0, 500.0
            assumptions.append("Run fluid/sodium use a temperature-neutral baseline (500 ml/h, 500 mg/L) because air temperature is unavailable.")
        else:
            fluid = 400.0 + 35.0 * max(0.0, app - 10.0)
            if hum is not None and hum > 70 and app > 18:
                fluid *= 1.10
            fluid = min(1000.0, max(300.0, fluid))
            conc = 500.0 if app < 20 else 700.0 if app < 25 else 900.0
            rationale.append(f"Fluid {fluid:.0f} ml/h and sodium {conc:.0f} mg/L from feels-like {app:.1f} °C" + (f", humidity {hum:.0f}%." if hum is not None else "."))
    if spec.athlete.sweat_rate_ml_per_h:
        fluid = min(1000.0, max(300.0 if not swim else 150.0, 0.8 * spec.athlete.sweat_rate_ml_per_h))
        rationale.append(f"Fluid set to ~80% of measured sweat rate ({spec.athlete.sweat_rate_ml_per_h:.0f} ml/h), capped at 1 L/h.")
    sodium = fluid * conc / 1000
    pre = [f"2-3 h before: ~{round(2 * spec.athlete.body_mass_kg / 10) * 10:.0f} g carbs (≈2 g/kg) + 500 ml fluid with ~{conc * 0.5:.0f} mg sodium."]
    schedule: list[str] = []
    minutes = duration_s / 60
    if swim:
        water = _stat(summary, "water_temp_c", "min")
        if minutes < 75:
            schedule.append("No feeds needed (<75 min): top up carbs and fluid pre-race.")
        else:
            drink = "warm (~35-40 °C) drink" if water is not None and water < 16 else "cool drink" if water is not None and water >= 21 else "ambient drink" if water is not None else "drink (warm or cool per race-morning water reading)"
            t = 45
            while t < minutes - 10:
                schedule.append(f"{t // 60}:{t % 60:02d}  feed: {carbs / 2:.0f} g carbs in {fluid / 2:.0f} ml {drink} (+{sodium / 2:.0f} mg sodium), <10 s on your back")
                t += 30
    else:
        if minutes < 60:
            schedule.append("Under 1 h: drink to thirst; optional carb mouth-rinse.")
        else:
            schedule.append(f"Every 20 min from 0:20: ~{carbs / 3:.0f} g carbs + ~{fluid / 3:.0f} ml fluid.")
            schedule.append(f"Sodium ~{sodium:.0f} mg/h (≈{conc:.0f} mg per litre of fluid) via drink mix or capsules.")
    return FuelPlan(
        carbs_g_per_h=carbs,
        fluid_ml_per_h=round(fluid),
        sodium_mg_per_h=round(sodium),
        sodium_mg_per_l=conc,
        total_carbs_g=round(carbs * hours),
        total_fluid_ml=round(fluid * hours),
        total_sodium_mg=round(sodium * hours),
        pre_race=pre,
        schedule=schedule,
        rationale=rationale,
    )


# --------------------------------------------------------------------------- gear


def _swim_gear(spec: RaceSpec, hours: float, s: dict[str, FieldStats] | None, gear: list[GearItem], flags: list[Flag], assumptions: list[str]) -> None:
    water = _stat(s, "water_temp_c", "min")
    ws = spec.wetsuit_allowed
    if water is None:
        gear.append(GearItem(item="Full wetsuit + neoprene cap packed; decide on race morning", reason="Water temperature unavailable: do not guess, use the official reading on the day.", priority="must"))
        flags.append(Flag(level="warn", code="WATER_TEMP_UNKNOWN", message="Water temperature not available; thermal kit decision is deferred to race morning."))
        assumptions.append("No wetsuit speed benefit assumed in pacing (water temperature unknown).")
    else:
        cat = water_category(water)
        label = f"water {water:.1f} °C ({cat.replace('_', ' ')})"
        if cat in ("extreme_cold", "cold"):
            if ws:
                gear.append(GearItem(item="Full-sleeve wetsuit", reason=f"{label}: cold-shock and hypothermia protection.", priority="must"))
            else:
                flags.append(Flag(level="critical" if cat == "extreme_cold" else "warn", code="NON_WETSUIT_COLD", message=f"Non-wetsuit swim in {label}: only if cold-acclimatised, with escort and a strict time cap."))
            gear.append(GearItem(item="Neoprene cap (or two silicone caps) + earplugs", reason=f"{label}: most heat is lost through the head.", priority="must"))
            if cat == "extreme_cold":
                gear.append(GearItem(item="Neoprene booties/gloves if rules allow", reason=f"{label}: protect hands and feet.", priority="recommended"))
                flags.append(Flag(level="critical", code="EXTREME_COLD_WATER", message=f"{label}: below 12 °C. Shorten exposure, have kayak support, enter gradually."))
            else:
                flags.append(Flag(level="warn", code="COLD_WATER", message=f"{label}: below 14 °C. Acclimatise, warm feeds, plan rewarming."))
            gear.append(GearItem(item="Rewarming kit: dry robe, hat, warm sweet drink", reason="Afterdrop: core temperature keeps falling for 20-40 min after exit.", priority="must"))
        elif cat == "cool":
            if ws:
                gear.append(GearItem(item="Full-sleeve wetsuit", reason=f"{label}: World Triathlon age-group rules make wetsuits mandatory at ≤{WT_WETSUIT_MANDATORY_MAX_C} °C.", priority="must"))
            gear.append(GearItem(item="Two silicone caps or thin neoprene cap", reason=label, priority="recommended"))
            if hours > 1.5:
                gear.append(GearItem(item="Insulated bottles for warm feeds", reason=f"{label} over {hours:.1f} h.", priority="recommended"))
        elif cat == "mild":
            if ws:
                gear.append(GearItem(item="Wetsuit optional (legal, ~5% faster)", reason=f"{label}: skip it if acclimatised and the event allows non-wetsuit.", priority="consider"))
            gear.append(GearItem(item="Silicone cap", reason=label, priority="recommended"))
        elif cat == "temperate":
            if ws:
                gear.append(GearItem(item="Sleeveless/short wetsuit only for short efforts", reason=f"{label}: overheating risk on long swims.", priority="consider"))
            gear.append(GearItem(item="Textile suit / jammer", reason=label, priority="recommended"))
        else:
            gear.append(GearItem(item="No wetsuit: textile or skin suit", reason=f"{label}: overheating risk." + (f" Wetsuits forbidden for age-groupers at ≥{WT_WETSUIT_FORBIDDEN_MIN_C} °C (World Triathlon)." if cat == "hot" else ""), priority="must"))
            if (cat == "hot" and hours > 1) or hours > 1.5:
                flags.append(Flag(level="critical" if cat == "hot" else "warn", code="WARM_WATER", message=f"{label}: heat-illness risk over {hours:.1f} h. Cool feeds, extra fluid, ease pace."))
            else:
                flags.append(Flag(level="info", code="WARM_WATER", message=f"{label}: no wetsuit; cool feeds if you take any."))
    gear.append(GearItem(item="Bright cap + tow float", reason="Visibility to boats, kayaks and safety crew.", priority="must"))
    gear.append(GearItem(item="Anti-chafe (neck, armpits)", reason="Salt water and repeated strokes.", priority="must"))
    cloud = _stat(s, "cloud_pct", "mean")
    goggles = "Tinted/mirrored goggles" if cloud is not None and cloud < 50 else "Clear or light-tint goggles" if cloud is not None else "Tinted + clear goggles (light unknown)"
    gear.append(GearItem(item=goggles, reason="Sighting into the light." if cloud is not None else "Cloud cover unavailable.", priority="recommended"))
    wave = _stat(s, "wave_height_m", "max")
    if wave is not None and wave > 1.5:
        flags.append(Flag(level="critical", code="ROUGH_WATER", message=f"Waves up to {wave:.1f} m: consider postponing or a sheltered course."))
    elif wave is not None and wave > 1.0:
        flags.append(Flag(level="warn", code="CHOPPY_WATER", message=f"Waves up to {wave:.1f} m: breathe bilaterally, sight more often, budget extra time."))
    wind = _stat(s, "wind_kmh", "max")
    if wind is not None and wind > 30:
        flags.append(Flag(level="warn", code="WIND_CHOP", message=f"Wind up to {wind:.0f} km/h: expect chop."))
    cur = _stat(s, "current_kmh", "max")
    if cur is not None and cur > 1.5:
        flags.append(Flag(level="warn", code="CURRENT", message=f"Surface current up to {cur:.1f} km/h: check direction vs course."))
    air = _stat(s, "air_temp_c", "min")
    if air is not None and air < 12:
        gear.append(GearItem(item="Changing robe + warm layers", reason=f"Air down to {air:.1f} °C after exit.", priority="must"))


def _run_gear(spec: RaceSpec, course: Course, hours: float, fluid: float, s: dict[str, FieldStats] | None, cond: Conditions | None, start: datetime, end: datetime, gear: list[GearItem], flags: list[Flag]) -> None:
    trail = spec.discipline.value == "trail_run"
    a_min, a_max = _stat(s, "apparent_temp_c", "min"), _stat(s, "apparent_temp_c", "max")
    if a_min is None and a_max is None:
        gear.append(GearItem(item="Layers for both cool and warm weather", reason="Temperature unavailable: pack for both, decide on the day.", priority="must"))
        flags.append(Flag(level="warn", code="TEMP_UNKNOWN", message="Air temperature not available; clothing decision deferred."))
    else:
        if a_min is not None and a_min < 0:
            gear.append(GearItem(item="Thermal base layer, gloves, hat", reason=f"Feels like {a_min:.0f} °C.", priority="must"))
        elif a_min is not None and a_min < 5:
            gear.append(GearItem(item="Long sleeve, gloves, headband", reason=f"Feels like {a_min:.0f} °C.", priority="must"))
        elif a_min is not None and a_min < 10:
            gear.append(GearItem(item="Arm warmers or light long sleeve", reason=f"Feels like {a_min:.0f} °C at the coolest.", priority="recommended"))
        if a_max is not None and a_max >= 20:
            gear.append(GearItem(item="Cap + sunglasses", reason=f"Feels like up to {a_max:.0f} °C.", priority="recommended"))
        if a_max is not None and a_max >= 25:
            gear.append(GearItem(item="Ice/cooling: buff, ice in cap at aid stations", reason=f"Feels like {a_max:.0f} °C: heat stress.", priority="must"))
            flags.append(Flag(level="critical" if a_max >= 30 else "warn", code="HEAT", message=f"Feels like up to {a_max:.0f} °C: pacing slowed, start conservatively, pre-cool."))
    precip = _stat(s, "precip_prob_pct", "max")
    if precip is not None and precip >= 50:
        gear.append(GearItem(item="Waterproof jacket (taped seams)" if trail else "Light rain shell", reason=f"Rain probability up to {precip:.0f}%.", priority="must" if trail else "recommended"))
    elif precip is not None and precip >= 30:
        gear.append(GearItem(item="Packable shell", reason=f"Rain probability up to {precip:.0f}%.", priority="consider"))
    gust = _stat(s, "gust_kmh", "max")
    if gust is not None and gust >= 50:
        flags.append(Flag(level="critical", code="EXPOSED_WIND", message=f"Gusts up to {gust:.0f} km/h: dangerous on exposed ridges."))
    elif gust is not None and gust >= 35:
        flags.append(Flag(level="warn", code="WINDY", message=f"Gusts up to {gust:.0f} km/h: windproof layer on exposed sections."))
    uv = _stat(s, "uv_index", "max")
    if uv is not None and uv >= 6:
        gear.append(GearItem(item="SPF 50 sunscreen", reason=f"UV index up to {uv:.0f}.", priority="must"))
    if trail:
        gear.append(GearItem(item="Lugged trail shoes", reason="Off-road grip, especially on descents.", priority="must"))
        if course.gain_per_km >= 40:
            gear.append(GearItem(item="Poles", reason=f"{course.gain_per_km:.0f} m climb per km.", priority="recommended"))
        gear.append(GearItem(item=f"Soft flasks: carry ≥{max(500, round(fluid / 250) * 250):.0f} ml", reason="About 1 h of fluid between aid points.", priority="must"))
    if cond and cond.sunrise and cond.sunset:
        if start < datetime.fromisoformat(cond.sunrise) or end > datetime.fromisoformat(cond.sunset):
            gear.append(GearItem(item="Headlamp + red rear light", reason=f"Race window is outside daylight (sunrise {cond.sunrise[-5:]}, sunset {cond.sunset[-5:]}).", priority="must"))
    elif trail and hours > 4:
        gear.append(GearItem(item="Headlamp", reason="Daylight times unavailable and race > 4 h.", priority="consider"))


# --------------------------------------------------------------------------- public API


def estimate_duration_s(spec: RaceSpec, course: Course) -> float:
    """Condition-neutral baseline duration; useful to size the forecast window."""
    return _pacing(spec, course, None)[1]


def build_race_plan(spec: RaceSpec, course: Course | None = None, conditions: Conditions | None = None, *, now: datetime | None = None, max_age_hours: float = DEFAULT_MAX_AGE_HOURS) -> RacePlan:
    now = now or datetime.now(timezone.utc)
    if course is None:
        if spec.distance_km is None:
            raise ValueError("Provide a GPX course or distance_km")
        course = flat_course(spec.distance_km, spec.lat, spec.lon)
    flags: list[Flag] = []
    assumptions: list[str] = []
    status, usable, gate_missing = _gate(conditions, spec, now, max_age_hours, flags)

    summary: dict[str, FieldStats] | None = None
    splits, duration_s, factors = _pacing(spec, course, None)
    for _ in range(2):  # conditions change duration, duration changes the window
        if usable is None:
            break
        start, end = race_window(spec.date, spec.start_time, duration_s / 3600)
        summary = summarize(usable.hourly, start, end)
        splits, duration_s, factors = _pacing(spec, course, summary)
    start, end = race_window(spec.date, spec.start_time, duration_s / 3600)

    if usable is not None and summary is not None:
        missing = assess_missing(summary, required_fields(spec.discipline))
        if missing and status is DataStatus.OK:
            status = DataStatus.PARTIAL_DATA
    else:
        missing = gate_missing or required_fields(spec.discipline)
    verified = status is DataStatus.OK and not missing

    if spec.discipline.is_swim and spec.athlete.css_s_per_100m is None:
        assumptions.append(f"No CSS given: default {fmt_pace(DEFAULT_CSS)}/100 m used.")
    if not spec.discipline.is_swim and spec.athlete.threshold_pace_s_per_km is None:
        assumptions.append(f"No threshold pace given: default {fmt_pace(DEFAULT_THRESHOLD_PACE)}/km used.")
    if course.source == "distance-only":
        assumptions.append("No GPX: course treated as flat.")
    if factors.get("heat_factor", 1.0) > 1.0:
        flags.append(Flag(level="info", code="HEAT_ADJUSTED", message=f"Pacing slowed {100 * (factors['heat_factor'] - 1):.1f}% for heat/humidity."))

    fuel = _fuel(spec, duration_s, summary, assumptions)
    gear: list[GearItem] = []
    hours = duration_s / 3600
    if spec.discipline.is_swim:
        _swim_gear(spec, hours, summary, gear, flags, assumptions)
    else:
        _run_gear(spec, course, hours, fuel.fluid_ml_per_h, summary, usable, start, end, gear, flags)

    if not verified:
        reason = {
            DataStatus.OUT_OF_HORIZON: "race date is outside the forecast horizon",
            DataStatus.STALE_DATA: "conditions are stale",
            DataStatus.PARTIAL_DATA: "some conditions are missing",
            DataStatus.OK: "some conditions are missing",
        }[status]
        if status is DataStatus.OK:
            status = DataStatus.PARTIAL_DATA
        flags.insert(0, Flag(level="critical", code="UNVERIFIED_BASELINE", message=f"{status.value}: {reason}. Missing: {', '.join(missing) or 'n/a'}. Baseline plan only; no conditions were invented. Re-run when live data covers the race window."))

    conditions_used = {k: v for k, v in (summary or {}).items() if v.available}
    sources = list(usable.sources) if usable else []
    sources.append("Deterministic engine: Riegel pacing, Minetti grade cost, rule-based fuelling & gear thresholds")
    return RacePlan(
        status=status,
        verified=verified,
        race=spec,
        course_name=course.name,
        course_source=course.source,
        distance_km=course.distance_km,
        gain_m=course.gain_m,
        loss_m=course.loss_m,
        estimated_duration_s=round(duration_s, 1),
        start_local=start.isoformat(timespec="minutes"),
        finish_local=end.isoformat(timespec="minutes"),
        timezone=usable.timezone if usable else None,
        avg_pace_s_per_km=round(duration_s / course.distance_km, 1),
        factors=factors,
        splits=splits,
        conditions_used=conditions_used,
        conditions_fetched_at=usable.fetched_at if usable else None,
        fuel=fuel,
        gear=gear,
        flags=flags,
        assumptions=assumptions,
        missing_fields=missing,
        sources=sources,
        generated_at=now,
    )
