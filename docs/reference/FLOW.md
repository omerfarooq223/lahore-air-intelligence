# Architecture & System Status

1. **Authoritative Data Ingestion:**
   - Ingestion across 15 monitoring stations in Lahore (odd IDs S01–S15 reporting PM2.5 in UTC; even IDs S02–S14 reporting AQI in PKT).
   - Timezone alignment to Pakistan Standard Time (PKT = UTC+5).
   - Sensor fault handling (causal 3-day freeze mask) and sentinel missing value (`-999`) handling.
   - Legacy US EPA 2012 piecewise inverse mapping for AQI-to-PM2.5 subindex conversion (MAE 0.4361 across 1,744 matched pairs).

2. **Feature Engineering & Time-Series Modeling:**
   - `FeatureBuilder` in `scripts/forecast_features.py` computing lag, rolling windows, missingness rates, calendar features, and horizon decay.
   - Ensembled architecture: 50% Ridge Regression ($\alpha = 100$) + 50% LightGBM Quantile Regressor ($q = 0.60$).
   - Strict walk-forward validation and causal training window purging to prevent data leakage.

3. **High-Performance Forecast Serving:**
   - Pure standard library Python serving runtime in `forecast.py` (`ForecastService`, `forecast(location, target_date)`).
   - Zero-dependency cold starts with sub-millisecond query lookups.
   - Full contract validation against 15 Lahore monitoring stations and supported target windows.

4. **Evidence-Grounded Policy Advisory Assistant (RAG):**
   - Grounded in 13 official provincial regulatory and public health directives in `docs/`.
   - Explicit document supersession (e.g., DOC-03 superseding DOC-02).
   - Multilingual support for English and Roman Urdu queries with automated normalization.
   - Adversarial prompt injection defense and quarantine mechanisms.
   - Dynamic tool-binding to `forecast.py` for live air quality numbers with truthful attribution.
   - 100% test coverage across 76 automated test scenarios in `rag/tests/`.

5. **Production Web Interface & Decoupled Deployment:**
   - **Unified Application Server:** Modern Flask API & UI server in `frontend/app.py` (`frontend.app:app`), serving static assets, health probes, bootstrap configuration, and query endpoints with CORS.
   - **Frontend:** Responsive, modern single-page interface in `frontend/` (`index.html`, `app.css`, `app.js`).
   - **Deployment Ready:** 1-Click Render Blueprint (`render.yaml`), `Procfile`, and Vercel edge configuration (`frontend/vercel.json`).
