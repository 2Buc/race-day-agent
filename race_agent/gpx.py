"""Deterministic GPX parsing: distance, smoothed elevation, gain/loss and per-km segments."""

from __future__ import annotations

import bisect
import math
import xml.etree.ElementTree as ET
from pathlib import Path

from .models import Course, CourseSegment

EARTH_RADIUS_M = 6_371_008.8
RESAMPLE_STEP_M = 25.0
SMOOTH_WINDOW = 5  # points of the 25 m resampled profile (~125 m moving average)

Point = tuple[float, float, float | None]


class GPXError(ValueError):
    """Raised when a GPX document cannot be turned into a course."""


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_M * math.asin(math.sqrt(a))


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def read_points(xml_text: str) -> tuple[str | None, list[Point]]:
    """Return (name, points) from track points, falling back to route points."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise GPXError(f"Invalid GPX XML: {exc}") from exc
    if _local(root.tag) != "gpx":
        raise GPXError("Root element is not <gpx>")
    name: str | None = None
    by_kind: dict[str, list[Point]] = {"trkpt": [], "rtept": []}
    for el in root.iter():
        tag = _local(el.tag)
        if tag == "name" and name is None and el.text and el.text.strip():
            name = el.text.strip()
        if tag not in by_kind:
            continue
        try:
            lat, lon = float(el.attrib["lat"]), float(el.attrib["lon"])
        except (KeyError, ValueError) as exc:
            raise GPXError(f"<{tag}> without valid lat/lon") from exc
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            raise GPXError(f"Coordinate out of range: {lat}, {lon}")
        ele: float | None = None
        for child in el:
            if _local(child.tag) == "ele" and child.text:
                try:
                    ele = float(child.text)
                except ValueError:
                    ele = None
        by_kind[tag].append((lat, lon, ele))
    points = by_kind["trkpt"] or by_kind["rtept"]
    if len(points) < 2:
        raise GPXError("GPX needs at least two track or route points")
    return name, points


def _interp(xs: list[float], ys: list[float], x: float) -> float:
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    i = bisect.bisect_right(xs, x)
    x0, x1 = xs[i - 1], xs[i]
    if x1 == x0:
        return ys[i]
    return ys[i - 1] + (ys[i] - ys[i - 1]) * (x - x0) / (x1 - x0)


def _fill_missing(eles: list[float | None], cum: list[float]) -> list[float]:
    known = [(d, e) for d, e in zip(cum, eles) if e is not None]
    kx, ky = [k[0] for k in known], [k[1] for k in known]
    return [e if e is not None else _interp(kx, ky, d) for d, e in zip(cum, eles)]


def _moving_average(vals: list[float], window: int) -> list[float]:
    half = window // 2
    out = []
    for i in range(len(vals)):
        lo, hi = max(0, i - half), min(len(vals), i + half + 1)
        out.append(sum(vals[lo:hi]) / (hi - lo))
    return out


def _gain_loss(prof_x: list[float], prof_y: list[float], start: float, end: float) -> tuple[float, float, float, float]:
    """Gain/loss on the piecewise-linear smoothed profile between two distances."""
    xs = [start] + [x for x in prof_x if start < x < end] + [end]
    ys = [_interp(prof_x, prof_y, x) for x in xs]
    gain = sum(max(0.0, b - a) for a, b in zip(ys, ys[1:]))
    loss = sum(max(0.0, a - b) for a, b in zip(ys, ys[1:]))
    return gain, loss, ys[0], ys[-1]


def build_course(points: list[Point], name: str | None = None, source: str = "gpx", segment_km: float = 1.0) -> Course:
    cum = [0.0]
    for (la1, lo1, _), (la2, lo2, _) in zip(points, points[1:]):
        cum.append(cum[-1] + haversine_m(la1, lo1, la2, lo2))
    total = cum[-1]
    if total < 10:
        raise GPXError("Course is shorter than 10 m")

    raw_eles = [p[2] for p in points]
    has_ele = sum(e is not None for e in raw_eles) >= 0.9 * len(raw_eles)
    n = int(total // RESAMPLE_STEP_M)
    grid = [i * RESAMPLE_STEP_M for i in range(n + 1)]
    if total - grid[-1] > 1e-6:
        grid.append(total)
    if has_ele:
        eles = _fill_missing(raw_eles, cum)
        smooth = _moving_average([_interp(cum, eles, d) for d in grid], SMOOTH_WINDOW)
    else:
        smooth = [0.0] * len(grid)

    segments: list[CourseSegment] = []
    step = segment_km * 1000
    start, idx = 0.0, 1
    while start < total - 1e-6:
        end = min(start + step, total)
        if total - end < 0.05 * step:  # fold a tiny tail (<50 m) into the last segment
            end = total
        gain, loss, e0, e1 = _gain_loss(grid, smooth, start, end) if has_ele else (0.0, 0.0, None, None)
        segments.append(
            CourseSegment(
                index=idx,
                start_km=round(start / 1000, 3),
                end_km=round(end / 1000, 3),
                distance_km=round((end - start) / 1000, 3),
                gain_m=round(gain, 1),
                loss_m=round(loss, 1),
                start_ele_m=None if e0 is None else round(e0, 1),
                end_ele_m=None if e1 is None else round(e1, 1),
            )
        )
        start, idx = end, idx + 1

    return Course(
        name=name,
        source=source,
        distance_km=round(total / 1000, 3),
        gain_m=round(sum(s.gain_m for s in segments), 1),
        loss_m=round(sum(s.loss_m for s in segments), 1),
        min_ele_m=round(min(smooth), 1) if has_ele else None,
        max_ele_m=round(max(smooth), 1) if has_ele else None,
        has_elevation=has_ele,
        start_lat=points[0][0],
        start_lon=points[0][1],
        end_lat=points[-1][0],
        end_lon=points[-1][1],
        is_loop=haversine_m(points[0][0], points[0][1], points[-1][0], points[-1][1]) < 250,
        point_count=len(points),
        segments=segments,
        profile=[(round(x, 1), round(y, 2)) for x, y in zip(grid, smooth)] if has_ele else [],
    )


def parse_gpx(path: str | Path | None = None, *, xml_text: str | None = None, segment_km: float = 1.0) -> Course:
    """Parse a GPX file (or raw XML) into a Course with per-km segments."""
    if xml_text is None:
        if path is None:
            raise GPXError("Provide a GPX path or GPX XML text")
        p = Path(path)
        if not p.is_file():
            raise GPXError(f"GPX file not found: {p}")
        xml_text = p.read_text(encoding="utf-8")
        source = f"gpx:{p.name}"
    else:
        source = "gpx:inline"
    name, points = read_points(xml_text)
    return build_course(points, name=name, source=source, segment_km=segment_km)


def flat_course(distance_km: float, lat: float | None = None, lon: float | None = None, segment_km: float = 1.0) -> Course:
    """A course with no elevation data, used when only a distance is known."""
    segments, start, idx = [], 0.0, 1
    while start < distance_km - 1e-9:
        end = min(start + segment_km, distance_km)
        if distance_km - end < 0.05 * segment_km:
            end = distance_km
        segments.append(CourseSegment(index=idx, start_km=round(start, 3), end_km=round(end, 3), distance_km=round(end - start, 3), gain_m=0.0, loss_m=0.0))
        start, idx = end, idx + 1
    return Course(name=None, source="distance-only", distance_km=round(distance_km, 3), start_lat=lat, start_lon=lon, segments=segments)
