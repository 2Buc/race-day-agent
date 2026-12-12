"""Typed contracts shared by the tools, the agent loop and the MCP server."""

from __future__ import annotations

import re
from datetime import date, datetime
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class Discipline(str, Enum):
    OPEN_WATER_SWIM = "open_water_swim"
    TRAIL_RUN = "trail_run"
    ROAD_RUN = "road_run"

    @property
    def is_swim(self) -> bool:
        return self is Discipline.OPEN_WATER_SWIM


class DataStatus(str, Enum):
    """Data-quality verdict. Anything other than OK means the plan is an unverified baseline."""

    OK = "OK"
    PARTIAL_DATA = "PARTIAL_DATA"
    STALE_DATA = "STALE_DATA"
    OUT_OF_HORIZON = "OUT_OF_HORIZON"


_SEVERITY = {
    DataStatus.OK: 0,
    DataStatus.PARTIAL_DATA: 1,
    DataStatus.STALE_DATA: 2,
    DataStatus.OUT_OF_HORIZON: 3,
}


def worst(*statuses: DataStatus) -> DataStatus:
    return max(statuses, key=_SEVERITY.__getitem__)


# --------------------------------------------------------------------------- course


class CourseSegment(BaseModel):
    index: int
    start_km: float
    end_km: float
    distance_km: float
    gain_m: float
    loss_m: float
    start_ele_m: float | None = None
    end_ele_m: float | None = None

    @property
    def net_grade(self) -> float:
        if self.distance_km <= 0:
            return 0.0
        return (self.gain_m - self.loss_m) / (self.distance_km * 1000)


class Course(BaseModel):
    name: str | None = None
    source: str = "gpx"
    distance_km: float
    gain_m: float = 0.0
    loss_m: float = 0.0
    min_ele_m: float | None = None
    max_ele_m: float | None = None
    has_elevation: bool = False
    start_lat: float | None = None
    start_lon: float | None = None
    end_lat: float | None = None
    end_lon: float | None = None
    is_loop: bool = False
    point_count: int = 0
    segments: list[CourseSegment] = Field(default_factory=list)
    # Smoothed elevation profile [[distance_m, ele_m], ...] sampled every 25 m (empty if no elevation).
    profile: list[tuple[float, float]] = Field(default_factory=list, repr=False)

    @property
    def gain_per_km(self) -> float:
        return self.gain_m / self.distance_km if self.distance_km else 0.0


# --------------------------------------------------------------------------- conditions


class HourlyPoint(BaseModel):
    """One hour of normalised conditions. None means the API did not supply the value."""

    time: str  # ISO local time at the venue, e.g. 2026-12-13T09:00
    air_temp_c: float | None = None
    apparent_temp_c: float | None = None
    humidity_pct: float | None = None
    dew_point_c: float | None = None
    precip_prob_pct: float | None = None
    precip_mm: float | None = None
    wind_kmh: float | None = None
    gust_kmh: float | None = None
    wind_dir_deg: float | None = None
    uv_index: float | None = None
    cloud_pct: float | None = None
    water_temp_c: float | None = None
    wave_height_m: float | None = None
    wave_period_s: float | None = None
    swell_height_m: float | None = None
    current_kmh: float | None = None


METRIC_FIELDS: tuple[str, ...] = tuple(f for f in HourlyPoint.model_fields if f != "time")


class FieldStats(BaseModel):
    min: float | None = None
    max: float | None = None
    mean: float | None = None
    n_hours: int = 0
    n_null: int = 0

    @property
    def available(self) -> bool:
        return self.n_hours > 0 and self.n_null < self.n_hours


class Conditions(BaseModel):
    status: DataStatus
    verified: bool
    discipline: Discipline
    lat: float
    lon: float
    date: date
    start_time: str
    duration_hours: float
    timezone: str | None = None
    fetched_at: datetime
    days_ahead: int
    horizon_days: dict[str, int]
    required_fields: list[str]
    missing_fields: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)
    sunrise: str | None = None
    sunset: str | None = None
    window_start: str
    window_end: str
    summary: dict[str, FieldStats] = Field(default_factory=dict)
    hourly: list[HourlyPoint] = Field(default_factory=list)


# --------------------------------------------------------------------------- race spec

_HHMM = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")


class AthleteProfile(BaseModel):
    threshold_pace_s_per_km: float | None = Field(default=None, gt=120, lt=900)
    css_s_per_100m: float | None = Field(default=None, gt=50, lt=300)
    body_mass_kg: float = Field(default=70.0, gt=30, lt=200)
    sweat_rate_ml_per_h: float | None = Field(default=None, gt=100, lt=3000)
    carb_tolerance_g_per_h: float = Field(default=90.0, ge=0, le=120)


class RaceSpec(BaseModel):
    name: str = "Race"
    discipline: Discipline
    date: date
    start_time: str = "09:00"
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    distance_km: float | None = Field(default=None, gt=0, le=400)
    wetsuit_allowed: bool = True
    athlete: AthleteProfile = Field(default_factory=AthleteProfile)

    @field_validator("start_time")
    @classmethod
    def _check_time(cls, v: str) -> str:
        if not _HHMM.match(v):
            raise ValueError("start_time must be HH:MM (24h, venue local time)")
        return v


# --------------------------------------------------------------------------- plan


class Split(BaseModel):
    index: int
    label: str
    distance_km: float
    gain_m: float = 0.0
    loss_m: float = 0.0
    grade_pct: float = 0.0
    effort_factor: float = 1.0
    pace_s_per_km: float
    split_s: float
    cumulative_s: float
    note: str | None = None


class FuelPlan(BaseModel):
    carbs_g_per_h: float
    fluid_ml_per_h: float
    sodium_mg_per_h: float
    sodium_mg_per_l: float
    total_carbs_g: float
    total_fluid_ml: float
    total_sodium_mg: float
    pre_race: list[str] = Field(default_factory=list)
    schedule: list[str] = Field(default_factory=list)
    rationale: list[str] = Field(default_factory=list)


class GearItem(BaseModel):
    item: str
    reason: str
    priority: Literal["must", "recommended", "consider"]


class Flag(BaseModel):
    level: Literal["info", "warn", "critical"]
    code: str
    message: str


class RacePlan(BaseModel):
    status: DataStatus
    verified: bool
    race: RaceSpec
    course_name: str | None = None
    course_source: str
    distance_km: float
    gain_m: float
    loss_m: float
    estimated_duration_s: float
    start_local: str
    finish_local: str
    timezone: str | None = None
    avg_pace_s_per_km: float
    factors: dict[str, float] = Field(default_factory=dict)
    splits: list[Split]
    conditions_used: dict[str, FieldStats] = Field(default_factory=dict)
    conditions_fetched_at: datetime | None = None
    fuel: FuelPlan
    gear: list[GearItem]
    flags: list[Flag]
    assumptions: list[str]
    missing_fields: list[str]
    sources: list[str]
    generated_at: datetime
