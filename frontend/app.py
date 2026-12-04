"""Lahore Smog Intelligence — Web UI Application Server.

A restrained, accessible web interface for the evidence-grounded smog advisory assistant
and air quality forecasting platform.
Provides both natural query interface, structured location/date query tools, and REST API.
"""
from __future__ import annotations

import os
from pathlib import Path
from flask import Flask, jsonify, request, send_from_directory

from rag import config
from rag.assistant import Assistant, get_assistant
from rag.documents import Corpus
from rag.forecast_adapter import ForecastAdapter

FRONTEND_DIR = Path(__file__).resolve().parent

app = Flask(
    __name__,
    static_folder=str(FRONTEND_DIR),
    static_url_path="",
)

# Enable CORS for cross-origin requests from decoupled frontends (e.g. Vercel)
try:
    from flask_cors import CORS
    CORS(app, resources={r"/*": {"origins": "*"}})
except ImportError:
    @app.after_request
    def _add_cors_headers(response):
        response.headers["Access-Control-Allow-Origin"] = "*"
        response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
        response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
        return response

# Shared corpus and assistant instance
_corpus = Corpus()
_assistant = get_assistant()


@app.route("/")
def index():
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.route("/static/<path:filename>")
def static_proxy(filename: str):
    return send_from_directory(FRONTEND_DIR, filename)


@app.route("/<path:filename>")
def root_static(filename: str):
    target = FRONTEND_DIR / filename
    if target.is_file() and FRONTEND_DIR in target.resolve().parents:
        return send_from_directory(FRONTEND_DIR, filename)
    return jsonify({"error": "Not found"}), 404



@app.route("/api/ask", methods=["POST"])
def api_ask():
    data = request.get_json(force=True, silent=True) or {}
    question = (data.get("question") or "").strip()
    area = (data.get("area") or "").strip()
    target_date = (data.get("date") or "").strip()

    if not question:
        if area and target_date:
            question = f"Forecast for {area} on {target_date}"
        elif area:
            question = f"Forecast for {area}"
        else:
            return jsonify({
                "error": "Question is required.",
                "answer": "Please provide a question or select an area and date.",
                "sources": [],
                "forecast_called": False,
            }), 400

    result = _assistant.ask(question)
    trace = _assistant.last_trace

    # Enrich cited sources with metadata
    doc_details = {}
    for doc_id in result.get("sources", []):
        if doc_id in _corpus.docs:
            d = _corpus.docs[doc_id]
            doc_details[doc_id] = {
                "id": d.doc_id,
                "title": d.title,
                "authority": d.authority,
                "status": d.status,
                "published": d.published.isoformat() if d.published else None,
                "official": d.official,
            }

    return jsonify({
        "question_id": result.get("question_id"),
        "question": question,
        "answer": result.get("answer"),
        "sources": result.get("sources", []),
        "forecast_called": result.get("forecast_called", False),
        "doc_details": doc_details,
        "trace": {
            "route": trace.route,
            "lang": trace.lang,
            "covered": trace.covered,
            "unsupported": trace.unsupported,
            "dates": trace.dates,
            "injection_flagged": trace.injection_flagged,
            "forecast_adapter_configured": _assistant.adapter.configured,
        },
    })


@app.route("/api/documents/<doc_id>")
def api_document(doc_id: str):
    doc_id = doc_id.upper()
    if doc_id not in _corpus.docs:
        return jsonify({"error": f"Document '{doc_id}' not found."}), 404
    d = _corpus.docs[doc_id]
    return jsonify({
        "id": d.doc_id,
        "title": d.title,
        "authority": d.authority,
        "status": d.status,
        "published": d.published.isoformat() if d.published else None,
        "official": d.official,
        "superseded": _corpus.is_superseded(d.doc_id),
        "replaced_by": _corpus.replaced_by.get(d.doc_id),
        "chunks": [
            {
                "index": c.index,
                "heading": c.heading,
                "lead": c.lead,
                "items": c.items,
            }
            for c in d.chunks
        ],
    })


@app.route("/api/bootstrap", methods=["GET"])
@app.route("/api/config", methods=["GET"])
def api_bootstrap():
    docs_summary = [
        {
            "id": d.doc_id,
            "title": d.title,
            "authority": d.authority,
            "status": d.status,
            "published": d.published.isoformat() if d.published else "N/A",
            "is_superseded": _corpus.is_superseded(d.doc_id),
            "replaced_by": _corpus.replaced_by.get(d.doc_id),
        }
        for d in sorted(_corpus.docs.values(), key=lambda x: x.doc_id)
    ]
    return jsonify({
        "status": "healthy",
        "service": "Lahore Smog Intelligence API",
        "areas": list(config.AREAS),
        "window_start": str(config.WINDOW_START),
        "window_end": str(config.WINDOW_END),
        "as_of_date": config.AS_OF_DATE.isoformat(),
        "hazardous_threshold": config.HAZARDOUS_THRESHOLD,
        "forecast_configured": _assistant.adapter.configured,
        "documents": docs_summary,
    })


@app.route("/api/backend-url", methods=["GET"])
def api_backend_url():
    url = (os.environ.get("BACKEND_API_URL") or os.environ.get("RENDER_URL") or "").strip().rstrip("/")
    return jsonify({"backendUrl": url})



@app.route("/health")
def health():
    return jsonify({
        "status": "healthy",
        "service": "Lahore Smog Intelligence",
        "forecast_adapter_configured": _assistant.adapter.configured,
        "documents_loaded": len(_corpus.docs),
    })


def main():
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", 5001))
    print(f"Starting Lahore Smog Intelligence UI on http://{host}:{port}")
    app.run(host=host, port=port, debug=False)


if __name__ == "__main__":
    main()
