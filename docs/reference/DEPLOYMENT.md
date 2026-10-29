# Lahore Smog Intelligence — Cloud Deployment Guide
## Decoupled Architecture: Backend on Render + Frontend on Vercel

This repository is configured for a robust, production-grade decoupled deployment:
- **Backend (API Service)**: Hosted on **Render** (persistent Linux container running Python + Gunicorn).
- **Frontend (Web Application)**: Hosted on **Vercel** (global Edge CDN serving static assets).
- **Cross-Origin Security**: Backend enables CORS (`flask-cors`) for seamless API requests from any Vercel domain or local environment.

---

## 1. Deploying the Backend on Render

The backend hosts the Flask API, the evidence-grounded RAG assistant, the 13 regulatory and medical directives (`docs/`), and the frozen champion PM2.5 forecasting model (`forecast.py`).

### Option A: Using Render Blueprints (`render.yaml`) — Recommended (1-Click)
1. Go to your [Render Dashboard](https://dashboard.render.com).
2. Click **New +** > **Blueprint**.
3. Select this GitHub repository (`lahore-air-intelligence`).
4. Render will detect `render.yaml` automatically and configure:
   - **Service Name**: `lahore-smog-intelligence-api`
   - **Runtime**: Python 3.11.9
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `gunicorn -w 2 -b 0.0.0.0:$PORT frontend.app:app`
   - **Health Check Path**: `/health`
   - **Environment Variables**:
     - `LAHORE_FORECAST_FN`: `forecast:forecast`
     - `RAG_AS_OF_DATE`: `2026-10-28`
5. Click **Apply**.
6. When deployment finishes, copy your Render service URL:
   `https://<your-service-name>.onrender.com`

### Option B: Manual Web Service Setup
If creating the Web Service manually on Render:
1. Click **New +** > **Web Service**.
2. Connect your GitHub repository.
3. Configure the settings:
   - **Name**: `lahore-smog-intelligence-api`
   - **Language**: `Python 3`
   - **Region**: Any (e.g., `Oregon (US West)` or `Frankfurt (EU Central)`)
   - **Branch**: `main`
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `gunicorn -w 2 -b 0.0.0.0:$PORT frontend.app:app`
   - **Instance Type**: `Free`
4. Under **Advanced** > **Environment Variables**, add:
   - `LAHORE_FORECAST_FN` = `forecast:forecast`
   - `RAG_AS_OF_DATE` = `2026-10-28`
   - `PYTHON_VERSION` = `3.11.9`
5. Under **Health Check Path**, enter: `/health`
6. Click **Create Web Service**.

---

## 2. Deploying the Frontend on Vercel

The frontend is a lightweight, high-performance static web application cleanly contained in the `frontend/` directory.

### Setup Steps:
1. Go to your [Vercel Dashboard](https://vercel.com/dashboard).
2. Click **Add New...** > **Project**.
3. Import your GitHub repository (`lahore-air-intelligence`).
4. Next to **Root Directory**, click **Edit** and select **`frontend`**.
5. Leave **Framework Preset** as `Other`.
6. Click **Deploy**.

---

## 3. Connecting the Frontend to the Render Backend

Once both services are deployed, link the frontend to your live Render backend URL using any of the following methods:

### Method 1: Vercel Environment Variables — Recommended (Zero Manual UI Input)
1. Go to your project on the [Vercel Dashboard](https://vercel.com/dashboard).
2. Navigate to **Settings** > **Environment Variables**.
3. Add a new variable:
   - **Key**: `BACKEND_API_URL` (or `RENDER_URL`)
   - **Value**: `https://<your-render-service>.onrender.com` (e.g., `https://lahore-smog-intelligence-api.onrender.com`)
   - **Environments**: Check `Production`, `Preview`, and `Development`.
4. Click **Save** and trigger a redeployment (or push a commit).
5. The build system automatically injects this URL into the frontend, and the site connects to Render immediately on page load!

### Method 2: In the Live UI (Zero Redeployments Needed)
1. Open your deployed Vercel site (`https://<your-project>.vercel.app`).
2. In the top-right header, click the **Backend Status Pill** (`Connecting to Backend...` or `Backend: Offline`).
3. In the modal, paste your Render URL (e.g. `https://lahore-smog-intelligence-api.onrender.com`).
4. Click **Test Connection** (verifies `/health` in real time).
5. Click **Save & Connect**.
6. The URL is saved in `localStorage`, and all queries immediately route to your Render backend!

### Method 3: Configure Default in `frontend/index.html`
In `frontend/index.html`, set the meta tag before pushing to GitHub:
```html
<meta name="backend-api-url" content="https://lahore-smog-intelligence-api.onrender.com">
```


---

## 4. Key Endpoints & Verification

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Service uptime, loaded documents count, and forecast status |
| `GET` | `/api/bootstrap` | City areas, forecast window, as-of-date, and document directory |
| `POST` | `/api/ask` | Natural language QA, extractive citations, trace audit, and PM2.5 forecasts |
| `GET` | `/api/documents/<doc_id>` | Detailed document metadata, official authority, and paragraph chunks |

### Smoke Test Command
Replace `<RENDER_URL>` with your actual Render URL:
```bash
# 1. Health check
curl -s https://<RENDER_URL>/health

# 2. Bootstrap check
curl -s https://<RENDER_URL>/api/bootstrap

# 3. Question check
curl -s -X POST https://<RENDER_URL>/api/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "When do schools switch to half-day timing?"}'
```

---

## 5. Free-Tier Cold Starts Note

Render Web Services on the free plan spin down after 15 minutes of inactivity. When a request arrives, Render takes **30–50 seconds** to boot the container:
- The frontend features an **automatic cold-start detector**: if the backend takes longer than 3.5s to respond, a prominent status banner explains that the Render instance is waking up so users know the system is booting normally.
- Once awake, response latency is sub-second.
