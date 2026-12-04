"""
app.py
------
Fake-review demo: score one review, many pasted reviews, or (locally only) a product page.

    GET  /                   the web page (static/index.html)
    GET  /health             {"status": "ok", "model": "ok", "db": "n/a", "version": ...}
    GET  /api/config         which features are switched on ({"url_scan": false} on the live server)
    GET  /api/model          model card: what it was trained on and how it scored
    POST /api/predict        {"text": "..."} -> probability of being machine-generated + top terms
    POST /api/predict-batch  {"reviews": ["...", ...]} or {"text": "<reviews separated by blank lines>"}
    POST /api/analyze-url    {"url": "https://..."}  LOCAL ONLY, see below

Product-URL analysis is off unless ENABLE_URL_SCAN=1 is set, and it is always off on Render or
Hugging Face even if the flag is set. Scraping stores from a public server breaks their terms,
gets blocked, and a public fetch-any-URL endpoint is an SSRF risk. See url_scan.py.

Run locally:   python app.py                          (http://127.0.0.1:5000)
With URLs:     ENABLE_URL_SCAN=1 python app.py        (PowerShell: $env:ENABLE_URL_SCAN=1; python app.py)
Production:    gunicorn app:app --bind 0.0.0.0:$PORT
"""

import os
import re
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory

from real_model import MODEL_FILE, load_model, load_model_card, predict_one

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
APP_VERSION = "2.1.0"
MAX_TEXT_CHARS = 5000
MIN_TEXT_CHARS = 20
MAX_BATCH_REVIEWS = 50
HOSTING_ENV_VARS = ("RENDER", "SPACE_ID")  # set by Render and by Hugging Face Spaces

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 256 * 1024  # reject request bodies over 256 KB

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


def url_scan_enabled():
    """True only when explicitly switched on AND not running on a hosting platform."""
    flag = os.environ.get("ENABLE_URL_SCAN", "").strip().lower() in {"1", "true", "yes"}
    hosted = any(os.environ.get(k) for k in HOSTING_ENV_VARS)
    return flag and not hosted


def _error(message, status):
    return jsonify({"success": False, "error": message}), status


def _clean(text):
    return re.sub(r"\s+", " ", text).strip()


def split_reviews(blob):
    """Split pasted text into reviews: by blank lines, or by line if there are no blank lines."""
    blob = blob.replace("\r\n", "\n").strip()
    chunks = re.split(r"\n\s*\n", blob)
    if len(chunks) == 1:
        chunks = blob.split("\n")
    return [c for c in (_clean(c) for c in chunks) if c]


def score_reviews(texts):
    """Score a list of raw review texts. Too-short / too-long items are skipped and counted."""
    results, skipped = [], {"too_short": 0, "too_long": 0}
    for text in texts:
        text = _clean(text)
        if len(text) < MIN_TEXT_CHARS:
            skipped["too_short"] += 1
            continue
        if len(text) > MAX_TEXT_CHARS:
            skipped["too_long"] += 1
            continue
        r = predict_one(MODEL, text, top_k=3)
        results.append({
            "text": text,
            "label": r["label"],
            "fake_probability": r["fake_probability"],
            "top_terms": r["top_terms"],
            "low_information": r["known_terms"] < 3,
        })
    probs = [r["fake_probability"] for r in results]
    n = len(results)
    summary = {
        "analyzed": n,
        "skipped": skipped,
        "looks_generated": sum(p >= 0.5 for p in probs),
        "strongly_generated": sum(p >= 0.8 for p in probs),
        "share_generated": round(sum(p >= 0.5 for p in probs) / n, 4) if n else None,
        "mean_probability": round(sum(probs) / n, 4) if n else None,
    }
    return results, summary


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


@app.get("/api/config")
def config():
    return jsonify({"url_scan": url_scan_enabled(), "max_batch_reviews": MAX_BATCH_REVIEWS})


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
    text = _clean(text)
    if len(text) < MIN_TEXT_CHARS:
        return _error(f"Paste a review of at least {MIN_TEXT_CHARS} characters", 400)
    if len(text) > MAX_TEXT_CHARS:
        return _error(f"text is longer than {MAX_TEXT_CHARS} characters", 400)

    result = predict_one(MODEL, text, top_k=6)
    result["low_information"] = result["known_terms"] < 3
    return jsonify({"success": True, "result": result})


@app.post("/api/predict-batch")
def predict_batch():
    if STARTUP_ERROR:
        return _error("Model is not loaded", 503)

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return _error("Send a JSON object with \"reviews\" (a list) or \"text\" (a string)", 400)

    if "reviews" in payload:
        reviews = payload["reviews"]
        if not isinstance(reviews, list) or not all(isinstance(r, str) for r in reviews):
            return _error("reviews must be a list of strings", 400)
    elif isinstance(payload.get("text"), str):
        reviews = split_reviews(payload["text"])
    else:
        return _error("Send \"reviews\" (a list of strings) or \"text\" (reviews separated by blank lines)", 400)

    if len(reviews) > MAX_BATCH_REVIEWS:
        return _error(f"At most {MAX_BATCH_REVIEWS} reviews per request (got {len(reviews)})", 400)

    results, summary = score_reviews(reviews)
    if not results:
        return _error(f"No reviews of at least {MIN_TEXT_CHARS} characters found", 400)
    return jsonify({"success": True, "summary": summary, "results": results})


@app.post("/api/analyze-url")
def analyze_url():
    if not url_scan_enabled():
        return _error("Product-URL analysis is only available when you run the app on your own computer "
                      "with ENABLE_URL_SCAN=1. It is switched off on the public server.", 404)
    if STARTUP_ERROR:
        return _error("Model is not loaded", 503)

    import url_scan  # imported only when the feature is on, so the public server never loads it

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or not isinstance(payload.get("url"), str):
        return _error("Send a JSON object like {\"url\": \"https://...\"}", 400)
    url = payload["url"].strip()
    if len(url) > 2048:
        return _error("URL is too long", 400)

    try:
        html = url_scan.fetch_html(url)
    except url_scan.UrlScanError as exc:
        return _error(str(exc), exc.status)

    reviews = url_scan.extract_reviews(html, max_reviews=MAX_BATCH_REVIEWS)
    if not reviews and url_scan.looks_like_bot_wall(html):
        return _error("The store answered with a CAPTCHA / bot check instead of the product page (Amazon does "
                      "this to scripts). Open the page in your browser, copy the reviews and use "
                      "\"Many reviews\" instead.", 502)
    if not reviews:
        return _error("No review text found on that page. Stores often load reviews with JavaScript or "
                      "block automated requests; open the reviews page, copy the reviews and use "
                      "\"Many reviews\" instead.", 422)

    results, summary = score_reviews(reviews)
    return jsonify({"success": True, "source": url, "summary": summary, "results": results})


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
