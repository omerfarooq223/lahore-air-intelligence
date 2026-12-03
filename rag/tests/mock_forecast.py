"""DETERMINISTIC MOCK FORECAST — FOR TESTS ONLY.

Numbers here are invented fixtures to exercise the assistant's logic. They are NOT forecasts
and must never be shown to users. Production code never imports this module.
"""
from __future__ import annotations

MOCK_IS_FIXTURE = True

# (location, target_date) -> pm25 ; anything else in the covered window defaults to DEFAULT_PM25
FIXTURE = {
    ("Gulberg", "2026-11-02"): 182.3,    # hazardous, half-day school band
    ("DHA", "2026-11-02"): 120.5,        # unhealthy, not hazardous
    ("Johar Town", "2026-11-03"): 80.0,  # good
    ("Cantt", "2026-10-29"): 250.0,      # exact full-closure boundary
    ("Model Town", "2026-11-04"): 165.0, # exact hazardous boundary
    ("Wagah", "2026-11-04"): 164.99,     # just below hazardous
    ("Shadman", "2026-11-05"): None,     # tool says unavailable
    ("Township", "2026-11-05"): -999.0,  # corrupt sentinel -> adapter must reject
}
DEFAULT_PM25 = 140.0
CALLS: list[tuple[str, str]] = []


def mock_forecast(location: str, target_date: str) -> dict:
    CALLS.append((location, target_date))
    pm = FIXTURE.get((location, target_date), DEFAULT_PM25)
    if pm is None:
        return {"location": location, "target_date": target_date, "pm25": None,
                "hazardous": None, "status": "unavailable", "source": "team_model"}
    return {"location": location, "target_date": target_date, "pm25": pm,
            "hazardous": pm >= 165, "status": "ok", "source": "team_model"}


def raising_forecast(location: str, target_date: str):
    CALLS.append((location, target_date))
    raise RuntimeError("model file missing")
