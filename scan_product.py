"""
scan_product.py
---------------
Scrape reviews from an e-commerce product URL and score them as genuine/fake
using saved model artifacts.

Examples:
  python scan_product.py --url "https://www.amazon.in/dp/B09XYZ1234" --model lr --pages 3
  python scan_product.py --url "https://www.flipkart.com/boAt-Rockerz-headphone/p/xyz" --model nb --pages 2 --output results.csv
"""

import argparse
import csv
import os
import re
import sys
import time
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse

import joblib
import nltk
import requests
from bs4 import BeautifulSoup
from nltk.corpus import stopwords
from tabulate import tabulate


DEFAULT_MODELS = {
    "lr": "model_lr.pkl",
    "nb": "model_nb.pkl",
}
DEFAULT_VECTORIZER = "tfidf_vectorizer.pkl"

# Hardcoded UA rotation (6 entries) as requested.
USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/123.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:124.0) Gecko/20100101 Firefox/124.0",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 13_6) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.4 Safari/605.1.15",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
    "Mozilla/5.0 (iPhone; CPU iPhone OS 17_4 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.4 Mobile/15E148 Safari/604.1",
    "Mozilla/5.0 (Linux; Android 14; Pixel 7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/123.0.6312.40 Mobile Safari/537.36",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Scrape product reviews from an e-commerce URL and classify as genuine/fake."
    )
    parser.add_argument("--url", required=True, help="Product page URL")
    parser.add_argument(
        "--model",
        choices=["lr", "nb"],
        default="lr",
        help="Model choice: lr or nb (default: lr)",
    )
    parser.add_argument(
        "--pages",
        type=int,
        default=3,
        help="Number of pages to scrape (default: 3, max: 10)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional CSV output path for full review results",
    )
    return parser.parse_args()


def validate_args(args):
    parsed = urlparse(args.url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        print("[ERROR] Invalid URL. Please provide a valid http/https product URL.")
        sys.exit(1)

    if args.pages < 1:
        print("[WARN] --pages must be >= 1. Using 1.")
        args.pages = 1
    if args.pages > 10:
        print("[WARN] --pages max is 10. Using 10.")
        args.pages = 10


def ensure_stopwords():
    try:
        return set(stopwords.words("english"))
    except LookupError:
        nltk.download("stopwords", quiet=True)
        try:
            return set(stopwords.words("english"))
        except LookupError:
            print("[WARN] NLTK stopwords unavailable. Proceeding without stopword removal.")
            return set()


def preprocess_text(text, stop_words):
    text = str(text).lower()
    text = re.sub(r"[^a-z\s]", "", text)
    tokens = text.split()
    tokens = [t for t in tokens if t not in stop_words and len(t) > 1]
    return " ".join(tokens).strip()


def load_artifacts(model_choice):
    model_path = DEFAULT_MODELS[model_choice]
    vectorizer_path = DEFAULT_VECTORIZER

    if not os.path.exists(model_path) or not os.path.exists(vectorizer_path):
        print("Run train.py first to generate model files.")
        sys.exit(1)

    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)
    return model, vectorizer


def build_page_variants(base_url, page_num):
    if page_num == 1:
        return [base_url]

    parsed = urlparse(base_url)
    current_query = parse_qs(parsed.query, keep_blank_values=True)

    variants = []

    # Variant 1: ?page=N or &page=N preserving existing query params.
    q1 = dict(current_query)
    q1["page"] = [str(page_num)]
    variants.append(urlunparse(parsed._replace(query=urlencode(q1, doseq=True))))

    # Variant 2: ?pageNumber=N or &pageNumber=N preserving existing query params.
    q2 = dict(current_query)
    q2["pageNumber"] = [str(page_num)]
    variants.append(urlunparse(parsed._replace(query=urlencode(q2, doseq=True))))

    # Variant 3/4: direct append forms requested explicitly.
    sep = "&" if parsed.query else "?"
    variants.append(f"{base_url}{sep}page={page_num}")
    variants.append(f"{base_url}{sep}pageNumber={page_num}")

    # Deduplicate while preserving order.
    deduped = []
    seen = set()
    for v in variants:
        if v not in seen:
            deduped.append(v)
            seen.add(v)
    return deduped


def text_or_na(element):
    if element is None:
        return "N/A"
    text = element.get_text(" ", strip=True)
    return text if text else "N/A"


def extract_rating(text):
    if not text:
        return "N/A"
    match = re.search(r"(\d+(?:\.\d+)?)", text)
    if not match:
        return "N/A"
    try:
        return float(match.group(1))
    except ValueError:
        return "N/A"


def looks_like_blocked_page(response_text, status_code):
    if status_code == 403:
        return True
    lowered = response_text.lower()
    signals = [
        "captcha",
        "enter the characters you see below",
        "robot check",
        "access denied",
        "temporarily blocked",
    ]
    return any(signal in lowered for signal in signals)


def request_with_variants(session, page_urls, user_agent, timeout=15):
    headers = {
        "User-Agent": user_agent,
        "Accept-Language": "en-US,en;q=0.9",
    }

    last_error = None
    saw_http_response = False
    for url in page_urls:
        try:
            response = session.get(url, headers=headers, timeout=timeout)
            saw_http_response = True
            blocked = looks_like_blocked_page(response.text, response.status_code)
            if blocked:
                print(f"[WARN] Page blocked/captcha detected at: {url}")
                return None, url, "blocked"

            if response.status_code >= 400:
                print(f"[WARN] HTTP {response.status_code} at: {url}")
                continue

            return response.text, url, "ok"
        except requests.RequestException as exc:
            last_error = exc
            continue
        finally:
            # Required delay between requests.
            time.sleep(2)

    if last_error is not None:
        print(f"[WARN] Request failed for page variants: {last_error}")
    if saw_http_response:
        return None, None, "http-error"
    return None, None, "network-error"


def collect_candidate_review_blocks(soup):
    blocks = []

    # Amazon primary selector.
    blocks.extend(soup.select('[data-hook="review"]'))

    # Flipkart and generic blocks with review-ish class names.
    blocks.extend(
        soup.find_all(
            ["div", "article", "li"],
            class_=lambda c: c and (
                "review" in str(c).lower()
                or "_6K-7Co" in str(c)
                or "t-ZTKy" in str(c)
            ),
        )
    )

    # Generic id/class containing review.
    blocks.extend(
        soup.find_all(
            ["div", "article", "li"],
            attrs={
                "id": lambda v: v and "review" in str(v).lower(),
            },
        )
    )

    # Deduplicate by object id while keeping order.
    deduped = []
    seen = set()
    for block in blocks:
        marker = id(block)
        if marker not in seen:
            deduped.append(block)
            seen.add(marker)
    return deduped


def extract_review_from_block(block):
    # Reviewer name candidates.
    reviewer = (
        text_or_na(block.select_one('[data-hook="genome-widget"]'))
        if block.select_one('[data-hook="genome-widget"]')
        else "N/A"
    )
    if reviewer == "N/A":
        reviewer = text_or_na(
            block.select_one(
                '[data-hook="review-author"], .reviewer, .user, ._2sc7ZR, .author'
            )
        )

    # Rating candidates.
    rating_text = text_or_na(
        block.select_one(
            '[data-hook="review-star-rating"], [data-hook="cmps-review-star-rating"], ._3LWZlK, .rating, [class*="star"]'
        )
    )
    rating = extract_rating(rating_text)

    # Title candidates.
    title = text_or_na(
        block.select_one(
            '[data-hook="review-title"], .review-title, .title, ._2-N8zT, h3, h4'
        )
    )

    # Body candidates.
    body = text_or_na(
        block.select_one(
            '[data-hook="review-body"], .review-text, .review-content, .t-ZTKy, ._6K-7Co, p, span'
        )
    )

    # Verified purchase candidates.
    verified_text = text_or_na(
        block.select_one('[data-hook="avp-badge"], .verified, [class*="verified"]')
    )
    verified = "verified" in verified_text.lower()

    # Date candidates.
    review_date = text_or_na(
        block.select_one('[data-hook="review-date"], .review-date, .date, time')
    )

    return {
        "reviewer_name": reviewer,
        "rating": rating,
        "review_title": title,
        "review_body": body,
        "verified_purchase": verified,
        "review_date": review_date,
    }


def generic_fallback_reviews(soup):
    fallback = []

    def has_review_class(value):
        if not value:
            return False
        if isinstance(value, (list, tuple, set)):
            joined = " ".join(str(v) for v in value)
        else:
            joined = str(value)
        return "review" in joined.lower()

    containers = soup.find_all(
        "div",
        attrs={
            "class": has_review_class,
        },
    )
    containers += soup.find_all(
        "div",
        attrs={
            "id": lambda v: v and "review" in str(v).lower(),
        },
    )

    for container in containers:
        for tag in container.find_all(["p", "span"]):
            text = tag.get_text(" ", strip=True)
            if len(text) > 30:
                fallback.append(
                    {
                        "reviewer_name": "N/A",
                        "rating": "N/A",
                        "review_title": "N/A",
                        "review_body": text,
                        "verified_purchase": False,
                        "review_date": "N/A",
                    }
                )

    # Deduplicate by review body content.
    deduped = []
    seen_bodies = set()
    for row in fallback:
        body_key = row["review_body"].strip().lower()
        if body_key not in seen_bodies:
            deduped.append(row)
            seen_bodies.add(body_key)
    return deduped


def extract_reviews_from_html(html):
    soup = BeautifulSoup(html, "html.parser")
    reviews = []

    blocks = collect_candidate_review_blocks(soup)
    for block in blocks:
        record = extract_review_from_block(block)
        reviews.append(record)

    if not reviews:
        reviews = generic_fallback_reviews(soup)

    # Deduplicate by body text, but keep rows even with many N/A fields.
    deduped = []
    seen = set()
    for review in reviews:
        body = str(review.get("review_body", "")).strip().lower()
        key = body if body else str(review)
        if key not in seen:
            deduped.append(review)
            seen.add(key)

    return deduped


def scrape_reviews(url, pages):
    session = requests.Session()
    all_reviews = []
    saw_html_success = False
    saw_blocked_signal = False

    for page_num in range(1, pages + 1):
        try:
            page_variants = build_page_variants(url, page_num)
            ua = USER_AGENTS[(page_num - 1) % len(USER_AGENTS)]

            html, used_url, status = request_with_variants(session, page_variants, ua)
            if status == "blocked":
                saw_blocked_signal = True
            if not html:
                print(f"[WARN] Skipping page {page_num}: unable to fetch content.")
                continue

            saw_html_success = True

            page_reviews = extract_reviews_from_html(html)
            print(
                f"[INFO] Page {page_num} ({used_url}) -> extracted {len(page_reviews)} reviews"
            )
            all_reviews.extend(page_reviews)
        except Exception as exc:
            # Required: keep loop alive on unhandled scraping exceptions.
            print(f"[WARN] Error while scraping page {page_num}: {exc}")
            continue

    # Final dedupe across pages by review body.
    deduped = []
    seen = set()
    for review in all_reviews:
        body_key = str(review.get("review_body", "")).strip().lower()
        if body_key not in seen:
            deduped.append(review)
            seen.add(body_key)
    return deduped, saw_html_success, saw_blocked_signal


def run_predictions(reviews, model, vectorizer, stop_words):
    bodies = [r.get("review_body", "N/A") for r in reviews]
    cleaned = [preprocess_text(text, stop_words) for text in bodies]
    features = vectorizer.transform(cleaned)

    labels = model.predict(features)

    confidences = None
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(features)
        confidences = probs.max(axis=1)

    output = []
    for i, review in enumerate(reviews):
        label = int(labels[i])
        conf_value = None
        if confidences is not None:
            conf_value = float(confidences[i])

        output.append(
            {
                "reviewer_name": review.get("reviewer_name", "N/A"),
                "rating": review.get("rating", "N/A"),
                "review_title": review.get("review_title", "N/A"),
                "review_body": review.get("review_body", "N/A"),
                "verified_purchase": review.get("verified_purchase", False),
                "review_date": review.get("review_date", "N/A"),
                "Pred_Label": label,
                "Pred_Class": "FAKE" if label == 1 else "GENUINE",
                "Pred_Confidence": round(conf_value * 100, 2) if conf_value is not None else "N/A",
            }
        )

    return output


def print_summary(url, results):
    total = len(results)
    fake_count = sum(1 for r in results if r["Pred_Label"] == 1)
    genuine_count = total - fake_count

    fake_pct = (fake_count / total * 100) if total else 0.0
    genuine_pct = (genuine_count / total * 100) if total else 0.0

    print("\n┌─────────────────────────────────────┐")
    print(f"│  Product URL : {url[:27].ljust(27)}│")
    print(f"│  Total Reviews Scraped : {str(total).ljust(11)}      │")
    print(f"│  ✅ Genuine  : {str(genuine_count).ljust(3)} ({genuine_pct:5.1f}%)      │")
    print(f"│  🚨 Fake     : {str(fake_count).ljust(3)} ({fake_pct:5.1f}%)      │")
    print("└─────────────────────────────────────┘")


def print_fake_table(results):
    fake_rows = [r for r in results if r["Pred_Label"] == 1]
    print("\nFake Reviews (Predicted):")
    if not fake_rows:
        print("No fake reviews detected.")
        return

    table_data = []
    for row in fake_rows:
        confidence = row["Pred_Confidence"]
        conf_text = f"{confidence:.2f}%" if isinstance(confidence, (int, float)) else "N/A"
        table_data.append(
            [
                row.get("reviewer_name", "N/A"),
                row.get("rating", "N/A"),
                row.get("review_title", "N/A"),
                conf_text,
            ]
        )

    print(
        tabulate(
            table_data,
            headers=["reviewer_name", "rating", "review_title", "confidence"],
            tablefmt="grid",
            showindex=False,
        )
    )


def save_results_csv(output_path, results):
    fieldnames = [
        "reviewer_name",
        "rating",
        "review_title",
        "review_body",
        "verified_purchase",
        "review_date",
        "Pred_Label",
        "Pred_Class",
        "Pred_Confidence",
    ]

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in results:
            safe_row = {k: row.get(k, "N/A") for k in fieldnames}
            writer.writerow(safe_row)

    print(f"[INFO] Saved full results to: {output_path}")


def main():
    args = parse_args()
    validate_args(args)

    try:
        model, vectorizer = load_artifacts(args.model)
    except Exception as exc:
        print(f"[ERROR] {exc}")
        sys.exit(1)

    stop_words = ensure_stopwords()

    try:
        reviews, saw_html_success, saw_blocked_signal = scrape_reviews(args.url, args.pages)
    except Exception as exc:
        print(f"[ERROR] Invalid or unreachable URL: {exc}")
        sys.exit(1)

    if not saw_html_success and not saw_blocked_signal:
        print("[ERROR] Invalid or unreachable URL.")
        sys.exit(1)

    if not reviews:
        print("Could not extract reviews. Site may be blocking or structure is unsupported.")
        sys.exit(0)

    results = run_predictions(reviews, model, vectorizer, stop_words)
    print_summary(args.url, results)
    print_fake_table(results)

    if args.output:
        save_results_csv(args.output, results)


if __name__ == "__main__":
    main()
