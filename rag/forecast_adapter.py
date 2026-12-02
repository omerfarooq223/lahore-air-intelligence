"""Adapter around the team's official ``forecast(location, target_date)`` function.

The adapter owns validation on both sides of the call:

* before: only covered areas and supported dates are ever sent to the tool;
* after: the returned object is checked against SPEC section 5 and anything doubtful is
  turned into ``status: "unavailable"`` (never a guessed number).

``executed`` is True only when the callable was actually invoked (even if it then raised or
returned "unavailable"). Raw tool output is kept in ``provenance`` for internal audit.

Wiring::

    import rag
    rag.configure_forecast(my_forecast)              # any callable(location, target_date)
    # or:  export LAHORE_FORECAST_FN="package.module:forecast"
"""
from __future__ import annotations

import importlib
import math
import os
from dataclasses import dataclass, field
from datetime import date
from numbers import Real
from typing import Any, Callable, Mapping

from . import config

ALLOWED_SOURCES = {"team_model", "reference_fallback"}
ENV_VAR = "LAHORE_FORECAST_FN"
MAX_PLAUSIBLE_PM25 = 2000.0


def is_hazardous(pm25: float) -> bool:
    """SPEC section 3: hazardous <=> PM2.5 >= 165 (equality included). Single source of truth."""
    return pm25 >= config.HAZARDOUS_THRESHOLD


def unavailable(location: str, target_date: str, source: str = "team_model") -> dict:
    return {"location": location, "target_date": target_date, "pm25": None,
            "hazardous": None, "status": "unavailable", "source": source}


@dataclass
class ForecastOutcome:
    result: dict
    executed: bool
    provenance: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.result.get("status") == "ok"


def _as_mapping(raw: Any) -> Mapping | None:
    if isinstance(raw, Mapping):
        return raw
    if hasattr(raw, "_asdict"):
        return raw._asdict()
    if hasattr(raw, "__dict__"):
        return vars(raw)
    return None


_UNSET = object()


class ForecastAdapter:
    def __init__(self, fn: Any = _UNSET):
        if fn is not _UNSET:
            self._fn = fn
            self._env_checked = True
        else:
            self._fn = None
            self._env_checked = False
        self.log: list[ForecastOutcome] = []

    # -- configuration ---------------------------------------------------
    def configure(self, fn: Callable[[str, str], Any] | None) -> None:
        self._fn, self._env_checked = fn, fn is not None

    def _resolve(self) -> Callable | None:
        if self._fn is None and not self._env_checked:
            self._env_checked = True
            spec = os.environ.get(ENV_VAR, "").strip()
            if spec and ":" in spec:
                mod, _, attr = spec.partition(":")
                try:
                    self._fn = getattr(importlib.import_module(mod), attr)
                except (ImportError, AttributeError):
                    self._fn = None
            if self._fn is None:
                try:
                    import sys
                    from pathlib import Path
                    root = Path(__file__).resolve().parents[1]
                    if (root / "forecast.py").is_file() and str(root) not in sys.path:
                        sys.path.insert(0, str(root))
                    mod = importlib.import_module("forecast")
                    self._fn = getattr(mod, "forecast", None)
                except Exception:
                    self._fn = None
        return self._fn

    @property
    def configured(self) -> bool:
        return self._resolve() is not None

    # -- validation ------------------------------------------------------
    @staticmethod
    def validate_request(location: str, target_date: str) -> str | None:
        """Return a reason string if the request must not reach the tool, else None."""
        if location not in config.AREAS:
            return "location_not_covered"
        try:
            d = date.fromisoformat(target_date)
        except (TypeError, ValueError):
            return "invalid_date"
        if not (config.WINDOW_START <= d <= config.WINDOW_END):
            return "date_out_of_window"
        return None

    @staticmethod
    def normalise(raw: Any, location: str, target_date: str) -> tuple[dict, list[str]]:
        issues: list[str] = []
        m = _as_mapping(raw)
        if m is None:
            return unavailable(location, target_date), ["tool returned a non-mapping object"]
        status = m.get("status")
        if status != "ok":
            if status != "unavailable":
                issues.append(f"unexpected status {status!r}")
            src = m.get("source") if m.get("source") in ALLOWED_SOURCES else "team_model"
            return unavailable(location, target_date, src), issues
        pm = m.get("pm25")
        src = m.get("source")
        bad = None
        if isinstance(pm, bool) or not isinstance(pm, Real) or not math.isfinite(float(pm)):
            bad = "pm25 is not a finite number"
        elif not (0.0 <= float(pm) <= MAX_PLAUSIBLE_PM25):
            bad = f"pm25 {pm!r} outside plausible range (sentinel or corrupt value)"
        elif src not in ALLOWED_SOURCES:
            bad = f"unknown source {src!r}"
        elif str(m.get("location", "")).strip().lower() != location.lower():
            bad = "tool answered for a different location"
        elif str(m.get("target_date", "")) != target_date:
            bad = "tool answered for a different date"
        if bad:
            return unavailable(location, target_date), issues + [bad]
        pm = float(pm)
        haz = is_hazardous(pm)
        if m.get("hazardous") is not None and bool(m.get("hazardous")) != haz:
            issues.append("tool hazardous flag disagreed with pm25>=165; recomputed from pm25")
        return ({"location": location, "target_date": target_date, "pm25": pm,
                 "hazardous": haz, "status": "ok", "source": src}, issues)

    # -- call ------------------------------------------------------------
    def call(self, location: str, target_date: str) -> ForecastOutcome:
        reason = self.validate_request(location, target_date)
        if reason:  # defence in depth: the assistant already validates
            out = ForecastOutcome(unavailable(location, target_date), False, {"refused": reason})
            self.log.append(out)
            return out
        fn = self._resolve()
        if fn is None:
            out = ForecastOutcome(unavailable(location, target_date), False, {"refused": "forecast_not_configured"})
            self.log.append(out)
            return out
        prov: dict = {"callable": getattr(fn, "__qualname__", repr(fn)),
                      "module": getattr(fn, "__module__", None)}
        try:
            raw = fn(location, target_date)
        except Exception as exc:  # the tool executed and failed: still "called"
            prov["error"] = f"{type(exc).__name__}: {exc}"
            out = ForecastOutcome(unavailable(location, target_date), True, prov)
        else:
            prov["raw"] = repr(raw)[:500]
            result, issues = self.normalise(raw, location, target_date)
            prov["issues"] = issues
            out = ForecastOutcome(result, True, prov)
        self.log.append(out)
        return out
