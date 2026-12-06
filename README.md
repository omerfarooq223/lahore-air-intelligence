<p align="center">
  <img src="assets/banner.svg" alt="Lahore Air Intelligence — PM2.5 Forecasting & Grounded Policy Advisory Platform" width="100%">
</p>

<p align="center">
  <strong>End-to-end air quality forecasting and evidence-grounded public health advisory for Lahore, Pakistan.</strong>
</p>

<p align="center">
  <a href="#key-capabilities">Capabilities</a> •
  <a href="#system-architecture">Architecture</a> •
  <a href="#quick-start">Quick Start</a> •
  <a href="#machine-learning-forecasting-engine">Forecasting</a> •
  <a href="#evidence-grounded-rag-advisory-assistant">Advisory RAG</a> •
  <a href="#unified-web-interface--rest-api">REST API</a> •
  <a href="#cloud-deployment-guide">Deployment</a>
</p>

---

An environmental intelligence platform built for Lahore, Pakistan. The system delivers 10-day ahead $\text{PM}_{2.5}$ predictions across 15 urban monitoring stations paired with an evidence-grounded, multilingual advisory assistant that answers public safety, school schedule, traffic restriction, and healthcare policy inquiries from official provincial directives.

---

## Key Capabilities

### 1. Precision Time-Series Forecasting (`forecast.py`)
- **Champion 50/50 Ensemble:** Combines Ridge Regression ($\alpha=100$) and LightGBM Quantile Regression ($q=0.60$).
- **Station-Level Coverage:** Predicts 10-day ahead $\text{PM}_{2.5}$ concentrations across 15 Lahore sectors (150 station-date pairs).
- **Zero-Dependency Serving:** Inference runs purely on the Python standard library—no heavy ML runtime dependencies required in production.
- **Hazardous Alerting:** Evaluates binary hazardous air quality flags where predicted $\text{PM}_{2.5} \ge 165\ \mu\text{g/m}^3$.

### 2. Evidence-Grounded Policy Advisory (`rag/`)
- **Verbatim Grounding:** Strictly extractive RAG over 13 official regulatory directives from the Punjab Environmental Protection Department, School Education Department, and Health Department.
- **Document Supersession Engine:** Automatically invalidates outdated regulations (e.g., [`DOC-03`](docs/DOC-03_provincial_education_directive.md) superseding [`DOC-02`](docs/DOC-02_2023_school_regulations.md)).
- **Adversarial Input Quarantining:** Defends against prompt injections and filters unofficial community bulletins.
- **Multilingual Support:** Processes natural language queries in both **English** and **Roman Urdu** (e.g., *"Kal Gulberg mein mask pehanna zaroori hai?"*).
- **Dynamic Tool Calling:** Routes spatial and temporal queries directly to the forecasting engine.

### 3. Production Web Application (`frontend/`)
- **Unified Interface:** Responsive single-page web application with live query execution, source inspection modal, and sector/date selectors.
- **Decoupled Deployment:** Static frontend ready for Vercel Edge CDN paired with a CORS-enabled Flask API backend for Render.

---

## System Architecture

```mermaid
flowchart TD
    subgraph Data Layer
        S1[Batch 1 Sensors<br>UTC, PM2.5]
        S2[Batch 2 Sensors<br>PKT, AQI]
        W[Weather History & Metadata]
        EPA[EPA 2012 Inversion Engine]
        S2 --> EPA
        EPA --> Clean[Authoritative Daily Sensor Store]
        S1 --> Clean
        W --> Clean
    end

    subgraph ML Forecasting
        Clean --> Feat[FeatureBuilder<br>Lags, Rolling, Calendar, Horizons]
        Feat --> Ens[Champion 50/50 Ensemble<br>Ridge-100 + LightGBM Quantile]
        Ens --> Preds[models/predictions.csv<br>150 Verified Station-Dates]
        Preds --> Service[ForecastService<br>forecast.py - Zero Dependency]
    end

    subgraph RAG Advisory Assistant
        Docs[Official Directives<br>13 Docs in docs/]
        Query[User Question<br>English / Roman Urdu] --> Normalizer[Text Normalizer & Router]
        Normalizer --> BM25[Passage Retrieval & Supersession Guard]
        Docs --> BM25
        BM25 --> Assistant[Grounding Assistant<br>rag/assistant.py]
        Service <-->|Tool Binding| Assistant
    end

    subgraph Application & Serving
        Assistant --> API[Flask REST API<br>frontend/app.py]
        Service --> API
        API --> UI[Responsive Web Interface<br>Vercel Edge / Render]
    end
```

---

## Quick Start

### 1. Installation

```bash
git clone https://github.com/omerfarooq223/lahore-air-intelligence.git
cd lahore-air-intelligence
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Query Forecasts Directly (Zero Dependencies)

The forecast serving engine runs on standard Python without requiring `scikit-learn` or `lightgbm` at runtime:

```bash
python3 -c 'from forecast import forecast; print(forecast("Gulberg", "2026-10-29"))'
```

```json
{
  "location": "Gulberg",
  "target_date": "2026-10-29",
  "pm25": 136.359292,
  "hazardous": false,
  "status": "ok",
  "source": "team_model"
}
```

### 3. Query the Advisory Assistant in Python

```python
import rag
from forecast import forecast

rag.configure_forecast(forecast)

response = rag.ask("At what PM2.5 level do schools switch to half-day timing?")
print("Answer:", response["answer"])
print("Cited Sources:", response["sources"])
```

### 4. Launch the Web Interface Locally

```bash
python3 frontend/app.py
```

Open [http://localhost:5001](http://localhost:5001) in your browser to interact with the web interface.

---

## Machine Learning Forecasting Engine

### Data Ingestion and Sensor Alignment
- **Dual-Batch Integration:** Stations `S01`–`S15` report across two distinct protocols:
  - Odd stations (`S01, S03, ..., S15`) report raw $\text{PM}_{2.5}$ in UTC (aligned to PKT, UTC+5).
  - Even stations (`S02, S04, ..., S14`) report AQI in PKT.
- **Legacy US EPA 2012 Inversion:** AQI values are converted to $\text{PM}_{2.5}$ concentration using the piecewise linear inverse implemented in `scripts/aqi_to_pm25_legacy.py` (MAE $0.4361\ \mu\text{g/m}^3$ across 1,744 matched pairs with zero hazardous boundary disagreements).
- **Causal Cleaning:** Missing records (`-999`) and sensor freezes are masked strictly using cutoff-available history to prevent data leakage.

### Model Performance

| Model | Evaluation Split | MAE ($\mu\text{g/m}^3$) | RMSE ($\mu\text{g/m}^3$) |
|---|---|---|---|
| Historical Baseline (7-Day Avg) | Development (4 Folds) | 14.94 | 23.15 |
| Ridge-100 | Development (4 Folds) | 13.19 | 21.39 |
| **Champion 50/50 Ensemble** | **Development (4 Folds)** | **12.83** (-14.1%) | **21.03** (-9.1%) |
| Historical Baseline (7-Day Avg) | Reserved Evaluation Block | 16.75 | 25.14 |
| **Champion 50/50 Ensemble** | **Reserved Evaluation Block** | **12.97** (-22.6%) | **21.38** (-14.9%) |

---

## Evidence-Grounded RAG Advisory Assistant

1. **Verbatim Grounding:** Extracts answers directly from official provincial notifications in [`docs/`](docs/).
2. **Document Supersession:** Enforces policy precedence (e.g., [`DOC-03`](docs/DOC-03_provincial_education_directive.md) overrides [`DOC-02`](docs/DOC-02_2023_school_regulations.md)).
3. **Roman Urdu & English Normalization:** Handles bilingual queries seamlessly (e.g., *"Buzurgon aur dama ke mareezon ke liye hazardous din mein kya hidayat hain?"*).
4. **Adversarial & Injection Defense:** Sanitizes inputs and quarantines embedded prompt-override attempts.
5. **Geographic & Temporal Bounds:** Refuses out-of-scope cities and unsupported dates transparently without hallucination.

---

## Unified Web Interface & REST API

The application server in [`frontend/app.py`](frontend/app.py) serves both the web interface and REST endpoints:

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/ask` | Submit natural language or structured location/date queries |
| `GET` | `/api/bootstrap` | Retrieve covered areas, forecast window, and document index |
| `GET` | `/api/documents/<id>` | Retrieve full content and metadata for a specific directive |
| `GET` | `/health` | Health check probe returning service status |
| `GET` | `/` | Serves the responsive single-page application |

```bash
curl -X POST http://localhost:5001/api/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the odd-even vehicle rule for Lahore?"}'
```

---

## Project Structure

<details>
<summary>Expand full directory layout</summary>

```text
lahore-air-intelligence/
├── assets/                            # Visual assets & documentation media
│   └── banner.svg                     # Repository header banner
│
├── frontend/                          # Unified web application & Flask API
│   ├── app.py                         # Flask API application server
│   ├── index.html                     # Responsive single-page interface
│   ├── app.css                        # Design system & responsive styles
│   ├── app.js                         # Dynamic client logic & API connection
│   ├── env.js                         # Runtime environment config
│   ├── inject_env.js                  # Vercel build-time env injector
│   ├── package.json                   # Frontend build script config
│   ├── vercel.json                    # Static headers & routing policy
│   └── api/backend-url.js             # Serverless backend URL resolver
│
├── rag/                               # Evidence-grounded advisory assistant
│   ├── assistant.py                   # Query routing, grounding, and synthesis
│   ├── documents.py                   # Corpus loading & supersession graph
│   ├── entities.py                    # Entity extraction (areas, dates, topics)
│   ├── textnorm.py                    # Roman Urdu and English normalization
│   ├── retrieval.py                   # Deterministic passage retrieval
│   ├── forecast_adapter.py            # Dynamic tool binding to forecast.py
│   ├── config.py                      # Geographic & temporal configuration
│   ├── eval/                          # Retrieval & adversarial evaluation
│   └── tests/                         # Unit & integration test suite (76 tests)
│
├── docs/                              # Policy corpus & technical references
│   ├── DOC-01_health_advisory_current.md
│   ├── DOC-02_2023_school_regulations.md (Superseded)
│   ├── DOC-03_provincial_education_directive.md
│   ├── ... (DOC-04 to DOC-13)
│   └── reference/                     # Technical architecture & deployment guides
│       ├── DEPLOYMENT.md              # Cloud deployment instructions (Render + Vercel)
│       ├── DECISIONS.md               # Model selection & engineering decision log
│       └── FLOW.md                    # Data flow & pipeline architecture
│
├── sensors/                           # Historical sensor observations
│   ├── batch_1_sensor_data.csv        # Odd stations (PM2.5, UTC)
│   └── batch_2_sensor_data.csv        # Even stations (AQI, PKT)
│
├── weather/                           # Meteorological context & metadata
│   ├── sensor_metadata.csv            # Station metadata & geographical mapping
│   └── weather_history.csv            # Historical weather records
│
├── holdout/                           # Evaluation benchmark specifications
│   ├── holdout_inputs.csv             # 150 covered (sensor, date) evaluation pairs
│   └── holdout_weather.csv            # Meteorological observations
│
├── scripts/                           # Reproducibility & training scripts
│   ├── aqi_to_pm25_legacy.py          # Legacy EPA 2012 AQI inversion
│   ├── data_pipeline.py               # Metadata-selected data cleaning pipeline
│   ├── forecast_features.py           # Feature engineering pipeline
│   ├── train_forecasts.py             # Model training & candidate builder
│   ├── evaluate_metadata_models.py    # Walk-forward cross-validation
│   ├── validate_predictions.py        # 150-row schema & contract validator
│   ├── validate_baseline.py           # Baseline validation
│   └── assistant_contracts.py         # Schema & contract verifiers
│
├── models/                            # Champion model outputs & verified predictions
│   ├── predictions.csv                # 150-row verified predictions across 15 stations
│   └── prediction_manifest.json       # SHA256 checksums & model configuration manifest
│
├── forecast.py                        # Zero-dependency forecast serving callable
├── Procfile                           # Production Gunicorn process definition
├── render.yaml                        # 1-Click Render Cloud Blueprint
└── requirements.txt                   # Complete platform, web API & ML pipeline dependencies
```

</details>

---

## Cloud Deployment Guide

The platform uses a decoupled deployment architecture:
- **Backend (Render):** Python Gunicorn API service (`frontend.app:app`) with a 1-click [`render.yaml`](render.yaml) Blueprint and `/health` check.
- **Frontend (Vercel):** Static web app in `frontend/` deployed on Vercel's Edge CDN, configured via the `BACKEND_API_URL` environment variable.

Full deployment instructions are available in [`docs/reference/DEPLOYMENT.md`](docs/reference/DEPLOYMENT.md).

---

## Test Suite and Verification

Run the 76 automated unit and integration tests:

```bash
python3 -m unittest discover rag/tests
```

Validate predictions schema and checksum:

```bash
python3 scripts/validate_predictions.py
```

---

## Security and Data Integrity

- **Zero Secrets Tracked:** No API keys, passwords, or credentials exist in the codebase.
- **Deterministic Runtimes:** Fixed random seeds with causal, reproducible data transformations.
- **Fail-Closed API:** Validates inputs against covered geographic boundaries and returns explicit status codes when data is unavailable.

---

## Author

- **Muhammad Omer Farooq** ([@omerfarooq223](https://github.com/omerfarooq223)) — [momerfarooq223@gmail.com](mailto:momerfarooq223@gmail.com)

> **Note:** Originally developed as part of the Loop Lab Hackathon, where it secured 5th position.

## License

This project is licensed under the [MIT License](LICENSE).
