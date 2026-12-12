"""Regenerate examples/sample_trail_25k.gpx.

Route geometry: a synthetic ~25 km loop through Box Hill / Headley Heath / Norbury Park / Ranmore (Surrey Hills),
with trail-like wiggle. Elevations: real Copernicus GLO-90 DEM values from the free Open-Meteo Elevation API.
"""

from __future__ import annotations

import math
from pathlib import Path

import httpx

from race_agent.gpx import haversine_m

WAYPOINTS = [
    (51.2546, -0.3290),  # Westhumble
    (51.2560, -0.3100),  # Box Hill summit
    (51.2510, -0.2990),  # Broadwood's Tower
    (51.2790, -0.2760),  # Headley Heath
    (51.2790, -0.3110),  # Mickleham Downs
    (51.2870, -0.3390),  # Norbury Park
    (51.2595, -0.3720),  # Polesden Lacey
    (51.2430, -0.3820),  # Ranmore Common
    (51.2440, -0.3450),  # Denbies hillside
    (51.2546, -0.3290),
]
STEP_M, TARGET_KM, WAVELENGTH_M = 25.0, 25.0, 450.0


def densify(amp_m: float) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    s_total = 0.0
    for (a_lat, a_lon), (b_lat, b_lon) in zip(WAYPOINTS, WAYPOINTS[1:]):
        d = haversine_m(a_lat, a_lon, b_lat, b_lon)
        n = max(1, int(d // STEP_M))
        m_lat = 111_320.0
        m_lon = 111_320.0 * math.cos(math.radians(a_lat))
        ux, uy = (b_lon - a_lon) * m_lon / d, (b_lat - a_lat) * m_lat / d
        for i in range(n):
            t = i / n
            off = amp_m * math.sin(2 * math.pi * (s_total + t * d) / WAVELENGTH_M) * math.sin(math.pi * t)
            pts.append((a_lat + (b_lat - a_lat) * t + ux * off / m_lat, a_lon + (b_lon - a_lon) * t - uy * off / m_lon))
        s_total += d
    pts.append(WAYPOINTS[-1])
    return pts


def length_km(pts: list[tuple[float, float]]) -> float:
    return sum(haversine_m(*a, *b) for a, b in zip(pts, pts[1:])) / 1000


def main() -> None:
    lo, hi = 0.0, 400.0
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if length_km(densify(mid)) < TARGET_KM else (lo, mid)
    pts = densify((lo + hi) / 2)
    sample = pts[::4] + [pts[-1]]
    eles: list[float] = []
    with httpx.Client(timeout=20) as c:
        for i in range(0, len(sample), 100):
            chunk = sample[i : i + 100]
            r = c.get("https://api.open-meteo.com/v1/elevation", params={"latitude": ",".join(f"{p[0]:.6f}" for p in chunk), "longitude": ",".join(f"{p[1]:.6f}" for p in chunk)})
            r.raise_for_status()
            eles += r.json()["elevation"]
    idx = list(range(0, len(pts), 4)) + [len(pts) - 1]
    full = []
    for k in range(len(pts)):
        j = max(i for i, v in enumerate(idx) if v <= k)
        if idx[j] == k or j == len(idx) - 1:
            full.append(eles[j])
        else:
            t = (k - idx[j]) / (idx[j + 1] - idx[j])
            full.append(eles[j] + (eles[j + 1] - eles[j]) * t)
    body = "\n".join(f'      <trkpt lat="{la:.6f}" lon="{lo_:.6f}"><ele>{e:.1f}</ele></trkpt>' for (la, lo_), e in zip(pts, full))
    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<gpx version="1.1" creator="race-day-agent scripts/make_sample_gpx.py" xmlns="http://www.topografix.com/GPX/1/1">
  <metadata>
    <name>Surrey Hills Trail 25K (sample)</name>
    <desc>Synthetic loop geometry over Box Hill, Headley Heath, Norbury Park and Ranmore; elevations from Copernicus DEM via Open-Meteo Elevation API.</desc>
  </metadata>
  <trk>
    <name>Surrey Hills Trail 25K (sample)</name>
    <trkseg>
{body}
    </trkseg>
  </trk>
</gpx>
"""
    out = Path(__file__).resolve().parents[1] / "examples" / "sample_trail_25k.gpx"
    out.parent.mkdir(exist_ok=True)
    out.write_text(xml, encoding="utf-8")
    print(f"wrote {out} ({len(pts)} points, {length_km(pts):.2f} km)")


if __name__ == "__main__":
    main()
