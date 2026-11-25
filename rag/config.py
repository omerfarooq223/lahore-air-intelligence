"""Static configuration for the advisory assistant (read-only inputs, no secrets)."""
from __future__ import annotations

import csv
import os
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = Path(os.environ.get("RAG_DOCS_DIR", ROOT / "docs"))

# SPEC section 3: hazardous is ALWAYS pm25 >= 165 (equality included).
HAZARDOUS_THRESHOLD = 165.0

FALLBACK_AREAS = (
    "Gulberg", "DHA", "Johar Town", "Model Town", "Wagah", "Thokar Niaz Baig",
    "Allama Iqbal Town", "Shadman", "Cantt", "Faisal Town", "Township",
    "Walled City", "Raiwind Road", "Bahria Town", "Airport Road",
)
FALLBACK_WINDOW = (date(2026, 10, 29), date(2026, 11, 7))


def load_areas() -> tuple[str, ...]:
    """Covered areas from weather/sensor_metadata.csv (fallback: constant list)."""
    path = ROOT / "weather" / "sensor_metadata.csv"
    try:
        with path.open(newline="", encoding="utf-8") as fh:
            areas = tuple(dict.fromkeys(r["area"].strip() for r in csv.DictReader(fh) if r.get("area")))
        if len(areas) == 15:
            return areas
    except (OSError, KeyError):
        pass
    return FALLBACK_AREAS


def load_window() -> tuple[date, date]:
    """Supported forecast target window = min/max target_date of holdout_inputs.csv."""
    path = ROOT / "holdout" / "holdout_inputs.csv"
    try:
        with path.open(newline="", encoding="utf-8") as fh:
            days = [date.fromisoformat(r["target_date"]) for r in csv.DictReader(fh)]
        if days:
            return min(days), max(days)
    except (OSError, KeyError, ValueError):
        pass
    return FALLBACK_WINDOW


AREAS = load_areas()
WINDOW_START, WINDOW_END = load_window()

# ---------------------------------------------------------------- Clocks & Dates
# 1. Actual Pakistan local date (PKT = UTC+5)
PKT_TZ = timezone(timedelta(hours=5))


def get_actual_local_date() -> date:
    """The real calendar date in Pakistan local time (PKT = UTC+5)."""
    return datetime.now(PKT_TZ).date()


REAL_TODAY = get_actual_local_date()

# 2. Explicitly configured challenge scenario date.
# A simulated forecast-origin date may ONLY be used if explicitly configured via
# RAG_SCENARIO_DATE / RAG_AS_OF_DATE or programmatically via set_scenario_date().
_CONFIGURED_SCENARIO_DATE: date | None = None


def get_configured_scenario_date() -> date | None:
    """Explicitly configured challenge scenario date, or None if unconfigured."""
    if _CONFIGURED_SCENARIO_DATE is not None:
        return _CONFIGURED_SCENARIO_DATE
    env = os.environ.get("RAG_SCENARIO_DATE") or os.environ.get("RAG_AS_OF_DATE")
    if env:
        try:
            return date.fromisoformat(env.strip())
        except ValueError:
            pass
    return None


def is_scenario_clock_configured() -> bool:
    return get_configured_scenario_date() is not None


def get_effective_date() -> date:
    """Effective clock: explicitly configured scenario date, or actual local date."""
    return get_configured_scenario_date() or get_actual_local_date()


def set_scenario_date(d: date | str | None) -> None:
    """Explicitly set or clear the challenge scenario date."""
    global _CONFIGURED_SCENARIO_DATE, AS_OF_DATE, IS_SIMULATED_ORIGIN
    if isinstance(d, str):
        d = date.fromisoformat(d.strip())
    _CONFIGURED_SCENARIO_DATE = d
    IS_SIMULATED_ORIGIN = d is not None
    AS_OF_DATE = get_effective_date()


_init_env = os.environ.get("RAG_SCENARIO_DATE") or os.environ.get("RAG_AS_OF_DATE")
IS_SIMULATED_ORIGIN = bool(_init_env)
AS_OF_DATE = get_effective_date()

MAX_FORECAST_CALLS = 25
MAX_QUESTION_CHARS = 2000


