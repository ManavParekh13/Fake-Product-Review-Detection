"""
app.py
------
Paste-a-review web demo.

    GET  /             the web page (static/index.html)
    GET  /health       {"status": "ok", "model": "ok", "db": "n/a", "version": ...}
    POST /api/predict  {"text": "..."} -> label, probability of being machine-generated, top terms

The server never fetches third-party pages. Scraping product sites from a public server breaks
their terms and gets blocked, so scraper.py / scan_product.py stay local command-line tools.

Run locally:   python app.py                      (http://127.0.0.1:5000)
Production:    gunicorn app:app --bind 0.0.0.0:$PORT
"""

import os
import re
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory

from real_model import MODEL_FILE, load_model, load_model_card, predict_one

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
APP_VERSION = "2.0.0"
MAX_TEXT_CHARS = 5000
MIN_TEXT_CHARS = 20

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024  # reject request bodies over 64 KB

MODEL = None
MODEL_CARD = {}
STARTUP_ERROR = None
try:
    # Only ever the repo's own model file, never a path from a request.
    MODEL = load_model(MODEL_FILE)
    MODEL_CARD = load_model_card()
except Exception as exc:  # reported by /health instead of crashing the worker
    STARTUP_ERROR = f"{type(exc).__name__}: {exc}"


def _version():
    commit = os.environ.get("RENDER_GIT_COMMIT") or os.environ.get("SPACE_COMMIT_SHA") or ""
    return f"{APP_VERSION}+{commit[:7]}" if commit else APP_VERSION


def _error(message, status):
    return jsonify({"success": False, "error": message}), status


@app.after_request
def _security_headers(resp):
    resp.headers.setdefault("X-Content-Type-Options", "nosniff")
    resp.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
    resp.headers.setdefault("Referrer-Policy", "no-referrer")
    resp.headers.setdefault(
        "Content-Security-Policy",
        "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; "
        "img-src 'self' data:; connect-src 'self'; base-uri 'none'; form-action 'self'",
    )
    return resp


@app.get("/")
def index():
    return send_from_directory(STATIC_DIR, "index.html")


@app.get("/health")
@app.get("/api/health")
def health():
    ok = STARTUP_ERROR is None
    body = {
        "status": "ok" if ok else "error",
        "model": "ok" if ok else "down",
        "db": "n/a",  # this app has no database
        "version": _version(),
    }
    if not ok:
        body["error"] = STARTUP_ERROR
    return jsonify(body), 200 if ok else 503


@app.get("/api/model")
def model_info():
    keys = ["model", "trained_on", "label_meaning", "train_rows", "test_rows", "test_metrics",
            "cross_dataset_ott_accuracy", "trained_at"]
    return jsonify({k: MODEL_CARD.get(k) for k in keys})


@app.post("/api/predict")
def predict():
    if STARTUP_ERROR:
        return _error("Model is not loaded", 503)

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return _error("Send a JSON object like {\"text\": \"...\"}", 400)
    text = payload.get("text")
    if not isinstance(text, str):
        return _error("text must be a string", 400)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) < MIN_TEXT_CHARS:
        return _error(f"Paste a review of at least {MIN_TEXT_CHARS} characters", 400)
    if len(text) > MAX_TEXT_CHARS:
        return _error(f"text is longer than {MAX_TEXT_CHARS} characters", 400)

    result = predict_one(MODEL, text, top_k=6)
    result["low_information"] = result["known_terms"] < 3
    return jsonify({"success": True, "result": result})


@app.errorhandler(413)
def too_large(_):
    return _error("Request body is too large", 413)


@app.errorhandler(404)
def not_found(_):
    return _error("Not found", 404)


@app.errorhandler(405)
def method_not_allowed(_):
    return _error("Method not allowed", 405)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=False)
