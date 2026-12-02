from __future__ import annotations
from datetime import date

from . import config
from .assistant import Assistant, get_assistant, reset_assistant

__all__ = [
    "ask", "configure_forecast", "configure_scenario_date",
    "set_scenario_date", "get_scenario_date", "get_actual_date",
    "Assistant", "reset_assistant",
]


def configure_forecast(fn) -> None:
    """Register the official ``forecast(location, target_date)`` callable."""
    get_assistant().adapter.configure(fn)


def configure_scenario_date(d: date | str | None) -> None:
    """Explicitly configure or clear the challenge scenario date clock."""
    config.set_scenario_date(d)
    get_assistant().set_scenario_date(d)


def set_scenario_date(d: date | str | None) -> None:
    """Alias for configure_scenario_date."""
    configure_scenario_date(d)


def get_scenario_date() -> date | None:
    """Return currently configured scenario date, or None if using actual local date."""
    return config.get_configured_scenario_date()


def get_actual_date() -> date:
    """Return the real Pakistan local calendar date (PKT = UTC+5)."""
    return config.get_actual_local_date()


def ask(question, question_id: str | None = None, as_of: date | None = None, scenario_date: date | None = None) -> dict:
    """SPEC section 6: returns {question_id, answer, sources, forecast_called}."""
    return get_assistant().ask(question, question_id, as_of=as_of, scenario_date=scenario_date)

