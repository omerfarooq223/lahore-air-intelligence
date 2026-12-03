"""UI smoke and integration tests for Lahore Smog Intelligence web application."""
import json
import unittest
from frontend.app import app


class TestWebUI(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_01_index_html_renders_required_elements(self):
        res = self.client.get("/")
        self.assertEqual(res.status_code, 200)
        html = res.data.decode("utf-8")

        # Required application branding and headings
        self.assertIn("Lahore Smog Intelligence", html)
        self.assertIn("Govt. of Punjab Directives", html)
        self.assertIn("Ask Advisory Assistant", html)

        # Masthead & status badges
        self.assertIn("id=\"forecast-status-badge\"", html)
        self.assertIn("Forecast Model:", html)

        # Scope bar parameters
        self.assertIn("15 Lahore Areas", html)
        self.assertIn("2026-10-29", html)
        self.assertIn("2026-11-07", html)
        self.assertIn("PM2.5 ≥ 165 µg/m³", html)

        # Form controls & IDs
        self.assertIn("id=\"query-input\"", html)
        self.assertIn("id=\"area-select\"", html)
        self.assertIn("id=\"date-select\"", html)
        self.assertIn("id=\"submit-btn\"", html)

        # All 15 areas present in area selector
        areas = [
            "Gulberg", "DHA", "Johar Town", "Model Town", "Wagah",
            "Thokar Niaz Baig", "Allama Iqbal Town", "Shadman", "Cantt",
            "Faisal Town", "Township", "Walled City", "Raiwind Road",
            "Bahria Town", "Airport Road"
        ]
        for area in areas:
            self.assertIn(f"<option value=\"{area}\">{area}</option>", html)

        # Example chips
        self.assertIn("At what PM2.5 level do schools switch to half-day timing?", html)
        self.assertIn("Which mask type is recommended", html)
        self.assertIn("odd-even license plate policy", html)

        # Result display containers
        self.assertIn("id=\"state-empty\"", html)
        self.assertIn("id=\"state-loading\"", html)
        self.assertIn("id=\"state-result\"", html)
        self.assertIn("id=\"res-answer-body\"", html)
        self.assertIn("id=\"res-sources-container\"", html)
        self.assertIn("id=\"doc-modal\"", html)

    def test_02_static_assets_serve_correctly(self):
        css_res = self.client.get("/static/app.css")
        self.assertEqual(css_res.status_code, 200)
        self.assertIn("--bg-app: #f8fafc", css_res.data.decode("utf-8"))

        js_res = self.client.get("/static/app.js")
        self.assertEqual(js_res.status_code, 200)
        self.assertIn("function submitQuery", js_res.data.decode("utf-8"))

    def test_03_api_ask_english_query(self):
        res = self.client.post("/api/ask", json={
            "question": "What is the policy for school closures during hazardous smog?"
        })
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertIn("DOC-03", data["sources"])
        self.assertIn("half-day", data["answer"].lower())
        self.assertIn("DOC-03", data["doc_details"])
        self.assertEqual(data["doc_details"]["DOC-03"]["status"], "current")

    def test_04_api_ask_roman_urdu_query(self):
        res = self.client.post("/api/ask", json={
            "question": "Buzurgon aur dama ke mareezon ke liye hazardous din mein kya hidayat hain?"
        })
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertTrue(len(data["sources"]) > 0)
        self.assertIn("answer", data)
        self.assertEqual(data["trace"]["lang"], "ur")

    def test_05_api_ask_structured_area_date_query(self):
        res = self.client.post("/api/ask", json={
            "area": "Gulberg",
            "date": "2026-11-02",
        })
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertIn("Gulberg", data["question"])
        self.assertIn("answer", data)
        if data["forecast_called"]:
            self.assertIn("Gulberg", data["answer"])
            self.assertIn("PM2.5 about", data["answer"])
        else:
            self.assertIn("not connected", data["answer"].lower())

    def test_06_api_ask_validation_empty_query(self):
        res = self.client.post("/api/ask", json={"question": ""})
        self.assertEqual(res.status_code, 400)
        data = res.get_json()
        self.assertIn("error", data)

    def test_07_api_document_inspection(self):
        # Valid current doc
        res = self.client.get("/api/documents/DOC-03")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data["id"], "DOC-03")
        self.assertEqual(data["status"], "current")
        self.assertFalse(data["superseded"])
        self.assertTrue(len(data["chunks"]) > 0)

        # Superseded doc
        res2 = self.client.get("/api/documents/DOC-02")
        self.assertEqual(res2.status_code, 200)
        data2 = res2.get_json()
        self.assertTrue(data2["superseded"])
        self.assertEqual(data2["replaced_by"], "DOC-03")

        # 404 doc
        res3 = self.client.get("/api/documents/DOC-99")
        self.assertEqual(res3.status_code, 404)

    def test_08_health_check(self):
        res = self.client.get("/health")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data["status"], "healthy")
        self.assertEqual(data["documents_loaded"], 13)

    def test_09_api_bootstrap_endpoint(self):
        res = self.client.get("/api/bootstrap")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data["status"], "healthy")
        self.assertEqual(len(data["areas"]), 15)
        self.assertEqual(len(data["documents"]), 13)
        self.assertIn("window_start", data)
        self.assertIn("window_end", data)
        self.assertIn("as_of_date", data)
        self.assertEqual(data["hazardous_threshold"], 165.0)


if __name__ == "__main__":
    unittest.main()
