from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_GPX = ROOT / "examples" / "sample_trail_25k.gpx"
TODAY = date(2026, 6, 1)
NOW = datetime(2026, 6, 1, 6, 0, tzinfo=timezone.utc)


@pytest.fixture
def sample_gpx() -> Path:
    return SAMPLE_GPX


@pytest.fixture
def race_day() -> date:
    return TODAY + timedelta(days=2)
