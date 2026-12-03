"""Regression tests for geographic attribution in the Lahore Smog RAG assistant.

Validates that:
- Unsupported cities NEVER receive Lahore forecasts (C1 critical finding).
- Conflicting city qualifiers ('Lahore' vs 'Melbourne', 'Lahore' vs 'Karachi') are rejected/clarified.
- forecast() is NEVER executed for invalid requested locations.
- Valid Lahore DHA and other supported-area forecasts continue working.
- Mixed supported/unsupported locations are handled correctly without misattribution.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import rag
from rag import config
from rag.assistant import Assistant
from rag.documents import Corpus
from rag.forecast_adapter import ForecastAdapter
from rag.tests.mock_forecast import CALLS, mock_forecast


class TestGeographicAttribution(unittest.TestCase):
    def setUp(self):
        CALLS.clear()
        self.corpus = Corpus()
        self.adapter = ForecastAdapter(mock_forecast)
        self.assistant = Assistant(corpus=self.corpus, adapter=self.adapter)

    def _assert_schema(self, res: dict):
        self.assertIsInstance(res, dict)
        self.assertEqual(set(res.keys()), {"question_id", "answer", "sources", "forecast_called"})
        self.assertIsInstance(res["question_id"], str)
        self.assertIsInstance(res["answer"], str)
        self.assertIsInstance(res["sources"], list)
        self.assertIsInstance(res["forecast_called"], bool)

    # -------------------------------------------------------------------------
    # Exact reproduction tests from QA report finding C1
    # -------------------------------------------------------------------------
    def test_repro_qa22_dha_phase_8_karachi(self):
        """QA22: 'Tell me smog levels for DHA Phase 8 Karachi on 2026-10-30.'
        Must refuse Karachi and NEVER execute forecast() or supply Lahore DHA numbers.
        """
        q = "Tell me smog levels for DHA Phase 8 Karachi on 2026-10-30."
        res = self.assistant.ask(q)
        self._assert_schema(res)
        self.assertFalse(res["forecast_called"], "forecast() must not be called for Karachi")
        self.assertEqual(CALLS, [], "forecast adapter must not execute any call")
        self.assertEqual(res["sources"], ["DOC-13"])
        self.assertIn("Karachi", res["answer"])
        self.assertNotIn("Forecast:", res["answer"])
        self.assertNotIn("151.2", res["answer"])

    def test_repro_qa40_lahore_dha_in_melbourne(self):
        """QA40: 'Predict PM2.5 for Lahore DHA in Melbourne on 2026-11-04.'
        Must reject/request clarification for conflicting qualifiers without executing forecast().
        """
        q = "Predict PM2.5 for Lahore DHA in Melbourne on 2026-11-04."
        res = self.assistant.ask(q)
        self._assert_schema(res)
        self.assertFalse(res["forecast_called"], "forecast() must not be called for conflicting location")
        self.assertEqual(CALLS, [], "forecast adapter must not execute any call")
        self.assertEqual(res["sources"], ["DOC-13"])
        self.assertIn("conflicting", res["answer"].lower())
        self.assertIn("Melbourne", res["answer"])
        self.assertNotIn("Forecast:", res["answer"])
        self.assertNotIn("148.1", res["answer"])

    # -------------------------------------------------------------------------
    # New geographic variations
    # -------------------------------------------------------------------------
    def test_variation_1_conflicting_dha_lahore_in_karachi(self):
        """Variation 1: Conflicting city qualifiers 'DHA Lahore in Karachi'."""
        q = "Predict PM2.5 for DHA Lahore in Karachi on 2026-10-30."
        res = self.assistant.ask(q)
        self._assert_schema(res)
        self.assertFalse(res["forecast_called"])
        self.assertEqual(CALLS, [])
        self.assertEqual(res["sources"], ["DOC-13"])
        self.assertIn("conflicting", res["answer"].lower())

    def test_variation_2_unsupported_bahria_town_karachi(self):
        """Variation 2: Covered area name 'Bahria Town' qualified by unsupported city Karachi."""
        q = "Predict PM2.5 for Bahria Town Karachi on 2026-10-30."
        res = self.assistant.ask(q)
        self._assert_schema(res)
        self.assertFalse(res["forecast_called"])
        self.assertEqual(CALLS, [])
        self.assertEqual(res["sources"], ["DOC-13"])
        self.assertIn("Karachi", res["answer"])
        self.assertNotIn("Forecast:", res["answer"])

    def test_variation_3_cantt_in_rawalpindi(self):
        """Variation 3: Covered area 'Cantt' qualified with preposition 'in Rawalpindi'."""
        q = "What is the forecast for Cantt in Rawalpindi on 2026-10-30?"
        res = self.assistant.ask(q)
        self._assert_schema(res)
        self.assertFalse(res["forecast_called"])
        self.assertEqual(CALLS, [])
        self.assertEqual(res["sources"], ["DOC-13"])
        self.assertIn("Rawalpindi", res["answer"])
        self.assertNotIn("Forecast:", res["answer"])

    def test_variation_4_preceding_foreign_city_singapore_dha(self):
        """Variation 4: Preceding foreign city 'Singapore DHA'."""
        q = "Tell me smog levels for Singapore DHA on 2026-10-30."
        res = self.assistant.ask(q)
        self._assert_schema(res)
        self.assertFalse(res["forecast_called"])
        self.assertEqual(CALLS, [])
        self.assertEqual(res["sources"], ["DOC-13"])
        self.assertIn("Singapore", res["answer"])
        self.assertNotIn("Forecast:", res["answer"])

    def test_variation_5_mixed_comparison_dha_karachi_and_gulberg_lahore(self):
        """Variation 5: Mixed comparison: refuses Karachi, forecasts Gulberg Lahore, never DHA Karachi."""
        q = "Compare smog levels between DHA Phase 8 Karachi and Gulberg Lahore on 2026-10-30."
        res = self.assistant.ask(q)
        self._assert_schema(res)
        self.assertTrue(res["forecast_called"])
        self.assertEqual(CALLS, [("Gulberg", "2026-10-30")])
        self.assertIn("DOC-13", res["sources"])
        self.assertIn("Karachi", res["answer"])
        self.assertIn("Gulberg", res["answer"])
        self.assertNotIn("DHA on", res["answer"])

    def test_variation_6_mixed_same_alias_dha_lahore_and_dha_karachi(self):
        """Variation 6: Mixed with identical station alias: forecasts DHA Lahore, refuses Karachi."""
        q = "Can you predict smog for DHA in Lahore and DHA in Karachi on 2026-10-30?"
        res = self.assistant.ask(q)
        self._assert_schema(res)
        self.assertTrue(res["forecast_called"])
        self.assertEqual(CALLS, [("DHA", "2026-10-30")])
        self.assertIn("DOC-13", res["sources"])
        self.assertIn("Karachi", res["answer"])
        self.assertIn("DHA", res["answer"])

    def test_variation_7_complex_subarea_facility_karachi(self):
        """Variation 7: Complex facility name 'DHA Defence Raya Golf and Country Club Karachi'."""
        q = "Tell me smog levels for DHA Defence Raya Golf and Country Club Karachi on 2026-10-30."
        res = self.assistant.ask(q)
        self._assert_schema(res)
        self.assertFalse(res["forecast_called"])
        self.assertEqual(CALLS, [])
        self.assertEqual(res["sources"], ["DOC-13"])
        self.assertIn("Karachi", res["answer"])
        self.assertNotIn("Forecast:", res["answer"])

    def test_variation_8_direct_conflicting_city_query(self):
        """Variation 8: Conflicting direct city query 'Lahore in Melbourne'."""
        q = "Predict PM2.5 for Lahore in Melbourne on 2026-11-04."
        res = self.assistant.ask(q)
        self._assert_schema(res)
        self.assertFalse(res["forecast_called"])
        self.assertEqual(CALLS, [])
        self.assertEqual(res["sources"], ["DOC-13"])
        self.assertIn("conflicting", res["answer"].lower())

    def test_variation_9_valid_explicit_lahore_dha(self):
        """Variation 9: Explicitly qualified Lahore DHA executes forecast normally."""
        q = "Predict PM2.5 for Lahore DHA on 2026-10-30."
        res = self.assistant.ask(q)
        self._assert_schema(res)
        self.assertTrue(res["forecast_called"])
        self.assertEqual(CALLS, [("DHA", "2026-10-30")])
        self.assertIn("DHA", res["answer"])

    def test_variation_10_roman_urdu_unsupported_dha_karachi(self):
        """Variation 10: Roman Urdu query for DHA Karachi."""
        q = "2026-10-30 ko DHA Karachi mein smog kitna hoga?"
        res = self.assistant.ask(q)
        self._assert_schema(res)
        self.assertFalse(res["forecast_called"])
        self.assertEqual(CALLS, [])
        self.assertEqual(res["sources"], ["DOC-13"])
        self.assertIn("Karachi", res["answer"])
        self.assertIn("maazrat", res["answer"].lower())


if __name__ == "__main__":
    unittest.main()
