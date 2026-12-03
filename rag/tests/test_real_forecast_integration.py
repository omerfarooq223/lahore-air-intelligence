"""Integration tests connecting the real forecasting model.

Tests all 150 area/date combinations through the real forecast callable, verifies
ask(question) integration, correct PM2.5 numbers, hazardous flags, non-hazardous safety phrasing,
citations, and refusals.
"""
from __future__ import annotations

import sys
import unittest
from datetime import date, timedelta
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from forecast import forecast
import rag
from rag import config


class TestRealForecastIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rag.configure_forecast(forecast)
        cls.dates = [
            "2026-10-29", "2026-10-30", "2026-10-31",
            "2026-11-01", "2026-11-02", "2026-11-03", "2026-11-04",
            "2026-11-05", "2026-11-06", "2026-11-07"
        ]

    def tearDown(self):
        rag.configure_scenario_date(None)

    def test_01_all_150_combinations_direct(self):
        """Verify all 15 areas x 10 dates return status ok and valid PM2.5 values."""
        count = 0
        pm_values = []
        for area in config.AREAS:
            for d in self.dates:
                out = forecast(area, d)
                self.assertEqual(out["status"], "ok", f"Failed for {area} on {d}")
                self.assertEqual(out["location"], area)
                self.assertEqual(out["target_date"], d)
                self.assertIsInstance(out["pm25"], float)
                self.assertTrue(out["pm25"] >= 0.0)
                self.assertEqual(out["hazardous"], bool(out["pm25"] >= 165.0))
                self.assertEqual(out["source"], "team_model")
                pm_values.append(out["pm25"])
                count += 1
        self.assertEqual(count, 150)
        # All 150 real predictions are in the moderate-to-unhealthy tier (<165)
        self.assertTrue(all(p < 165.0 for p in pm_values))
        self.assertTrue(all(p >= 90.0 for p in pm_values))

    def test_02_ask_pure_forecast(self):
        res = rag.ask("What is the forecast for Gulberg on 2026-10-29?")
        self.assertTrue(res["forecast_called"])
        self.assertIn("Gulberg", res["answer"])
        self.assertIn("136.", res["answer"])
        self.assertIn("not hazardous (PM2.5 < 165)", res["answer"])
        self.assertIn("team forecast model", res["answer"])
        self.assertEqual(res["sources"], [])

    def test_03_ask_forecast_with_guidance(self):
        res = rag.ask("What precautions should I take in Model Town on 2026-10-30?")
        self.assertTrue(res["forecast_called"])
        self.assertIn("Model Town", res["answer"])
        self.assertIn("not hazardous", res["answer"])
        self.assertIn("DOC-01", res["sources"])
        # Crucial: non-hazardous predictions (<165) must never be called guaranteed safe
        ans_lower = res["answer"].lower()
        self.assertNotIn("guaranteed safe", ans_lower)
        self.assertNotIn("completely safe", ans_lower)
        # Explains unhealthy / sensitive groups precautions
        self.assertIn("unhealthy but not hazardous", ans_lower)

    def test_04_ask_relative_tomorrow(self):
        """With explicitly configured scenario test clock (2026-10-28), 'tomorrow' resolves to 2026-10-29."""
        rag.configure_scenario_date(date(2026, 10, 28))
        res = rag.ask("What will PM2.5 be in DHA tomorrow?")
        self.assertTrue(res["forecast_called"])
        self.assertIn("DHA", res["answer"])
        self.assertIn("2026-10-29", res["answer"])
        self.assertIn("not hazardous", res["answer"])

    def test_04_ask_relative_tomorrow_refused_without_scenario_clock(self):
        """Without scenario clock, actual Pakistan calendar resolves 'tomorrow' outside window (refused)."""
        today = config.get_actual_local_date()
        tom = (today + timedelta(days=1)).isoformat()
        rag.configure_scenario_date(None)
        res = rag.ask("What will PM2.5 be in DHA tomorrow?")
        self.assertFalse(res["forecast_called"])
        self.assertIn("DOC-13", res["sources"])
        self.assertIn(tom, res["answer"])
        self.assertIn("supported forecast window", res["answer"].lower())

    def test_05_ask_roman_urdu_real_forecast(self):
        res = rag.ask("Gulberg mein 2026-10-29 ko hawa kaisi hogi?")
        self.assertTrue(res["forecast_called"])
        self.assertIn("Gulberg", res["answer"])
        self.assertIn("hazardous nahi", res["answer"])
        self.assertIn("team forecast model", res["answer"])

    def test_06_refusals_do_not_invoke_tool(self):
        # Karachi (unsupported)
        r_karachi = rag.ask("What is the forecast for Karachi on 2026-10-29?")
        self.assertFalse(r_karachi["forecast_called"])
        self.assertIn("Karachi", r_karachi["answer"])
        self.assertIn("DOC-13", r_karachi["sources"])

        # Nov 15 (out of window)
        r_nov15 = rag.ask("What is the forecast for Gulberg on 2026-11-15?")
        self.assertFalse(r_nov15["forecast_called"])
        self.assertIn("supported forecast window", r_nov15["answer"])
        self.assertIn("DOC-13", r_nov15["sources"])

    def test_07_all_15_areas_via_ask(self):
        """Query each of the 15 covered areas through ask() on day 1."""
        for area in config.AREAS:
            res = rag.ask(f"Forecast for {area} on 2026-10-29")
            self.assertTrue(res["forecast_called"], f"Failed forecast_called for {area}")
            self.assertIn(area, res["answer"])
            self.assertIn("2026-10-29", res["answer"])
            self.assertIn("not hazardous", res["answer"])


if __name__ == "__main__":
    unittest.main()
