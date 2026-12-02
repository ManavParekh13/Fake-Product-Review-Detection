import re
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import requests
from bs4 import BeautifulSoup
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

from inference import load_artifacts, predict_texts_with_details


BASE_DIR = Path(__file__).resolve().parent
MAX_URL_REVIEWS = 50
MAX_REVIEW_CHARS = 5000
REQUEST_TIMEOUT = 20
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024  # reject request bodies over 64 KB
CORS(app, resources={r"/api/*": {"origins": "*"}})


def _load_model_artifacts():
    vectorizer_path = str(BASE_DIR / "tfidf_vectorizer.pkl")

    lr_model, vectorizer, _ = load_artifacts(
        model_choice="lr",
        model_path=str(BASE_DIR / "model_lr.pkl"),
        vectorizer_path=vectorizer_path,
    )
    nb_model, _, _ = load_artifacts(
        model_choice="nb",
        model_path=str(BASE_DIR / "model_nb.pkl"),
        vectorizer_path=vectorizer_path,
    )
    return {
        "lr": lr_model,
        "nb": nb_model,
        "vectorizer": vectorizer,
    }


ARTIFACTS = None
STARTUP_ERROR = None
try:
    ARTIFACTS = _load_model_artifacts()
except Exception as exc:
    STARTUP_ERROR = str(exc)


def _normalize_whitespace(text):
    return re.sub(r"\s+", " ", str(text or "")).strip()


def _is_valid_http_url(url):
    try:
        parsed = urlparse(url)
        return parsed.scheme in {"http", "https"} and bool(parsed.netloc)
    except Exception:
        return False


def _is_review_like(text):
    text = _normalize_whitespace(text)
    if len(text) < 25 or len(text) > 1500:
        return False

    lowered = text.lower()
    blocked_fragments = [
        "cookie",
        "privacy policy",
        "terms of use",
        "javascript",
        "sign in",
        "add to cart",
        "buy now",
    ]
    if any(fragment in lowered for fragment in blocked_fragments):
        return False

    letters = sum(ch.isalpha() for ch in text)
    if letters < 15:
        return False

    return True


def _extract_review_texts_from_html(html, max_reviews):
    soup = BeautifulSoup(html, "html.parser")

    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()

    collected = []
    seen = set()

    selectors = [
        '[data-hook="review-body"]',
        '[data-hook="review"] [data-hook="review-body"]',
        '[itemprop="reviewBody"]',
        '.review-text',
        '.review-content',
        '.review-description',
        '.customer-review',
        '.review',
        '[class*="review"] p',
        '[id*="review"] p',
    ]

    def add_candidate(raw_text):
        text = _normalize_whitespace(raw_text)
        if not _is_review_like(text):
            return

        key = text.lower()
        if key in seen:
            return

        seen.add(key)
        collected.append(text)

    for selector in selectors:
        for node in soup.select(selector):
            add_candidate(node.get_text(" ", strip=True))
            if len(collected) >= max_reviews:
                return collected

    containers = soup.find_all(
        ["div", "article", "li"],
        class_=lambda c: c and "review" in str(c).lower(),
    )
    containers += soup.find_all(
        ["div", "article", "li"],
        id=lambda v: v and "review" in str(v).lower(),
    )

    for container in containers:
        for node in container.find_all(["p", "span"]):
            add_candidate(node.get_text(" ", strip=True))
            if len(collected) >= max_reviews:
                return collected

    # Final fallback: use long paragraph snippets when explicit review nodes are absent.
    if not collected:
        for node in soup.find_all("p"):
            text = _normalize_whitespace(node.get_text(" ", strip=True))
            if len(text) < 40 or len(text) > 1800:
                continue

            key = text.lower()
            if key in seen:
                continue

            seen.add(key)
            collected.append(text)
            if len(collected) >= max_reviews:
                return collected

    return collected


def _extract_metadata_fallback(html, max_reviews):
    soup = BeautifulSoup(html, "html.parser")
    snippets = []

    title = _normalize_whitespace(soup.title.get_text(" ", strip=True) if soup.title else "")
    if title:
        snippets.append(f"Product page title: {title}")

    meta_description = soup.find("meta", attrs={"name": "description"})
    if meta_description and meta_description.get("content"):
        snippets.append(_normalize_whitespace(meta_description.get("content")))

    og_description = soup.find("meta", attrs={"property": "og:description"})
    if og_description and og_description.get("content"):
        snippets.append(_normalize_whitespace(og_description.get("content")))

    deduped = []
    seen = set()
    for snippet in snippets:
        if len(snippet) < 20:
            continue
        key = snippet.lower()
        if key in seen:
            continue
        seen.add(key)
        deduped.append(snippet)
        if len(deduped) >= max_reviews:
            break

    return deduped


def _rule_based_analysis(text, rating=None, verified=None):
    signals = []
    fake_score = 0

    if len(text) < 15:
        signals.append({"label": "Too short (<15 chars)", "triggered": True})
        fake_score += 30
    else:
        signals.append({"label": "Adequate length", "triggered": False})

    excl = text.count("!")
    if excl >= 3:
        signals.append({"label": f"{excl} exclamation marks", "triggered": True})
        fake_score += 25
    else:
        signals.append({"label": "Normal punctuation", "triggered": False})

    words = re.findall(r"\b\w+\b", text.lower())
    freq = {}
    for word in words:
        freq[word] = freq.get(word, 0) + 1
    max_freq = max(freq.values()) if freq else 0
    if max_freq > 4:
        signals.append({"label": f"Word repeated {max_freq}x", "triggered": True})
        fake_score += 25
    else:
        signals.append({"label": "No word repetition", "triggered": False})

    all_words = text.split()
    if all_words:
        caps_count = sum(1 for w in all_words if len(w) > 1 and w == w.upper())
        caps_ratio = caps_count / len(all_words)
    else:
        caps_ratio = 0.0

    if caps_ratio > 0.5:
        signals.append(
            {
                "label": f"{round(caps_ratio * 100)}% ALL-CAPS words",
                "triggered": True,
            }
        )
        fake_score += 20
    else:
        signals.append({"label": "Normal capitalization", "triggered": False})

    parsed_rating = None
    if rating not in (None, ""):
        try:
            parsed_rating = int(rating)
        except ValueError:
            parsed_rating = None

    if parsed_rating in (1, 5) and len(text) < 40:
        signals.append({"label": "Extreme rating + short text", "triggered": True})
        fake_score += 20
    elif parsed_rating is not None:
        signals.append({"label": "Rating/length ratio OK", "triggered": False})

    if verified == "No":
        signals.append({"label": "Unverified purchase", "triggered": True})
        fake_score += 10
    elif verified == "Yes":
        signals.append({"label": "Verified purchase", "triggered": False})

    fake_score = min(fake_score, 100)
    return {
        "fake_score": fake_score,
        "signals": signals,
    }


def _fake_probability_from_prediction(pred_label, confidence):
    conf_pct = float(confidence) * 100.0 if confidence is not None else 50.0
    return conf_pct if int(pred_label) == 1 else (100.0 - conf_pct)


def _predict_with_model(texts, model_key):
    labels, confidences, fake_probs = predict_texts_with_details(
        texts,
        ARTIFACTS[model_key],
        ARTIFACTS["vectorizer"],
    )
    if confidences is None:
        confidences = [None] * len(texts)
    if fake_probs is None:
        fake_probs = [
            _fake_probability_from_prediction(labels[i], confidences[i])
            for i in range(len(texts))
        ]
    else:
        fake_probs = [float(prob) * 100.0 for prob in fake_probs]
    return labels, confidences, fake_probs


@app.get("/")
def serve_frontend():
    return send_from_directory(str(BASE_DIR), "fake_review_detector_constructivist.html")


@app.get("/api/health")
def health():
    return jsonify(
        {
            "ok": STARTUP_ERROR is None,
            "model_loaded": STARTUP_ERROR is None,
            "error": STARTUP_ERROR,
        }
    )


@app.post("/api/analyze-text")
def analyze_text_api():
    if STARTUP_ERROR:
        return jsonify({"success": False, "error": STARTUP_ERROR}), 500

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"success": False, "error": "Send a JSON object"}), 400

    raw_text = payload.get("review_text", "")
    if not isinstance(raw_text, str):
        return jsonify({"success": False, "error": "review_text must be a string"}), 400
    review_text = _normalize_whitespace(raw_text)
    if not review_text:
        return jsonify({"success": False, "error": "review_text is required"}), 400
    if len(review_text) > MAX_REVIEW_CHARS:
        return jsonify(
            {"success": False, "error": f"review_text is longer than {MAX_REVIEW_CHARS} characters"}
        ), 400

    rating = payload.get("rating")
    if rating in ("", None):
        rating = None
    else:
        try:
            rating = int(rating)
        except (TypeError, ValueError):
            return jsonify({"success": False, "error": "rating must be a whole number from 1 to 5"}), 400
        if not 1 <= rating <= 5:
            return jsonify({"success": False, "error": "rating must be a whole number from 1 to 5"}), 400

    verified = payload.get("verified")
    if verified in ("", None):
        verified = None
    elif verified not in ("Yes", "No"):
        return jsonify({"success": False, "error": "verified must be 'Yes' or 'No'"}), 400

    lr_labels, lr_conf, lr_fake_probs = _predict_with_model([review_text], "lr")
    nb_labels, nb_conf, nb_fake_probs = _predict_with_model([review_text], "nb")

    rule_info = _rule_based_analysis(review_text, rating=rating, verified=verified)

    lr_fake_prob = float(lr_fake_probs[0])
    nb_fake_prob = float(nb_fake_probs[0])
    ml_fake_prob = (lr_fake_prob + nb_fake_prob) / 2.0

    # Rule score only nudges the ML estimate upward when suspicious signals are present.
    combined_fake_prob = int(round(min(100.0, ml_fake_prob + (0.25 * rule_info["fake_score"]))))

    is_fake = combined_fake_prob >= 50
    confidence = combined_fake_prob if is_fake else 100 - combined_fake_prob

    result = {
        "isFake": bool(is_fake),
        "confidence": int(confidence),
        "signals": rule_info["signals"],
        "lrResult": {
            "isFake": bool(int(lr_labels[0]) == 1),
            "conf": int(round(float(lr_conf[0]) * 100.0)) if lr_conf[0] is not None else 50,
        },
        "nbResult": {
            "isFake": bool(int(nb_labels[0]) == 1),
            "conf": int(round(float(nb_conf[0]) * 100.0)) if nb_conf[0] is not None else 50,
        },
    }
    return jsonify({"success": True, "result": result})


@app.post("/api/analyze-url")
def analyze_url_api():
    if STARTUP_ERROR:
        return jsonify({"success": False, "error": STARTUP_ERROR}), 500

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"success": False, "error": "Send a JSON object"}), 400
    url = _normalize_whitespace(payload.get("url", ""))
    try:
        max_reviews = int(payload.get("max_reviews", 25) or 25)
    except (TypeError, ValueError):
        return jsonify({"success": False, "error": "max_reviews must be a number"}), 400
    max_reviews = min(max(max_reviews, 1), MAX_URL_REVIEWS)

    if not url:
        return jsonify({"success": False, "error": "url is required"}), 400
    if not _is_valid_http_url(url):
        return jsonify({"success": False, "error": "Please provide a valid http/https URL"}), 400

    try:
        response = requests.get(
            url,
            headers={"User-Agent": USER_AGENT, "Accept-Language": "en-US,en;q=0.9"},
            timeout=REQUEST_TIMEOUT,
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        return jsonify({"success": False, "error": f"Could not fetch URL: {exc}"}), 400

    review_texts = _extract_review_texts_from_html(response.text, max_reviews=max_reviews)
    if not review_texts:
        review_texts = _extract_metadata_fallback(response.text, max_reviews=max_reviews)

    if not review_texts:
        return jsonify(
            {
                "success": False,
                "error": "Could not extract usable text from this URL. Try a direct product page with visible content.",
            }
        ), 422

    lr_labels, lr_conf, lr_fake_probs = _predict_with_model(review_texts, "lr")
    nb_labels, nb_conf, nb_fake_probs = _predict_with_model(review_texts, "nb")

    lr_fake_count = int(np.sum(np.array(lr_labels) == 1))
    nb_fake_count = int(np.sum(np.array(nb_labels) == 1))

    lr_fake_pct = float(np.mean(lr_fake_probs))
    nb_fake_pct = float(np.mean(nb_fake_probs))
    combined_fake_pct = round((lr_fake_pct + nb_fake_pct) / 2)

    overall_is_fake = combined_fake_pct >= 50
    overall_conf = combined_fake_pct if overall_is_fake else (100 - combined_fake_pct)

    signals = [
        {
            "label": f"{lr_fake_count} of {len(review_texts)} flagged FAKE by Logistic Regression",
            "triggered": lr_fake_count > 0,
        },
        {
            "label": f"{nb_fake_count} of {len(review_texts)} flagged FAKE by Naive Bayes",
            "triggered": nb_fake_count > 0,
        },
        {
            "label": f"Average fake likelihood: {combined_fake_pct}%",
            "triggered": combined_fake_pct >= 40,
        },
        {
            "label": f"Source host: {urlparse(url).netloc}",
            "triggered": False,
        },
    ]

    result = {
        "isFake": bool(overall_is_fake),
        "confidence": int(round(overall_conf)),
        "signals": signals,
        "lrResult": {
            "isFake": bool(lr_fake_pct >= 50),
            "conf": int(round(lr_fake_pct if lr_fake_pct >= 50 else (100 - lr_fake_pct))),
        },
        "nbResult": {
            "isFake": bool(nb_fake_pct >= 50),
            "conf": int(round(nb_fake_pct if nb_fake_pct >= 50 else (100 - nb_fake_pct))),
        },
        "reviewsExtracted": len(review_texts),
        "sampleReviews": review_texts[:3],
    }

    return jsonify({"success": True, "result": result})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
