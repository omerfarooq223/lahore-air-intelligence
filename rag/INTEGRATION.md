# Forecast Adapter Integration Guide

This document explains how to connect a custom forecast model to the evidence-grounded advisory assistant.

---

## 1. Modular Architecture

You do not need to modify any forecasting, preprocessing, or training scripts to integrate with RAG.
The RAG module lives inside `rag/` and connects to any forecasting model through a clean adapter interface.

---

## 2. Forecast Function Contract

Your forecast function must accept `(location: str, target_date: str)` and return a dictionary:

```python
def forecast(location: str, target_date: str) -> dict:
    ...
```

### Expected Return Structure:
```python
{
    "location": str,             # e.g. "Gulberg"
    "target_date": "YYYY-MM-DD", # e.g. "2026-11-02"
    "pm25": float | None,        # finite positive float, or None if unavailable
    "hazardous": bool | None,    # True if pm25 >= 165.0 else False (None if unavailable)
    "status": "ok" | "unavailable",
    "source": "team_model" | "reference_fallback"
}
```

### Important Guardrails:
1. **Never return sentinels as numbers**: If sensor data had `-999` or no forecast exists, return `"status": "unavailable"`, `"pm25": None`, `"hazardous": None`.
2. **Hazardous boundary**: Strictly `pm25 >= 165.0` (equality included).
3. **Covered locations**: Only the 15 Lahore locations from `weather/sensor_metadata.csv`.
4. **Supported dates**: `2026-10-29` to `2026-11-07` (10 holdout days). For anything outside, return `"status": "unavailable"`.

---

## 3. How to Wire Your Forecast into RAG

### Option A: Programmatic (Recommended in runner scripts)
```python
import rag
from your_module import forecast  # your official forecast callable

# Register your forecast tool:
rag.configure_forecast(forecast)

# Now ask() automatically uses your live model:
response = rag.ask("Should my kids go to school in Gulberg on 2026-11-02?")
print(response)
# {
#   "question_id": "...",
#   "answer": "...",
#   "sources": ["DOC-03"],
#   "forecast_called": True
# }
```

### Option B: Environment Variable (Zero Code Change)
Set the environment variable pointing to your callable:
```bash
export LAHORE_FORECAST_FN="scripts.your_script:forecast"
```
The adapter will dynamically load and use it when `rag.ask(...)` runs.

---

## 4. Testing Your Forecast Function with RAG

You can run the assistant test suite against your function by passing it to `configure_forecast`:
```bash
python3 -m unittest discover -s rag/tests -p "test_*.py" -v
```

Or run an interactive check:
```python
import rag
from your_module import forecast

rag.configure_forecast(forecast)
print(rag.ask("What is the PM2.5 forecast for Model Town on 2026-11-04?"))
```
