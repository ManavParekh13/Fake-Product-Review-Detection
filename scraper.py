"""
scraper.py
----------
Scrapes Amazon product reviews (Review Text, Rating, Verified Purchase, Date)
and saves them to reviews_scraped.csv.

IMPORTANT NOTE:
Amazon actively blocks scrapers. This script uses realistic headers and delays,
but you may still encounter CAPTCHAs or blocks. If scraping fails, use the
sample dataset (reviews.csv) included in the project to run the ML pipeline.

Usage:
    python scraper.py
"""

import requests
from bs4 import BeautifulSoup
import csv
import time
import random
import re
from urllib.parse import urlparse

# ── Configuration ─────────────────────────────────────────────────────────────

# Paste Amazon URLs here.
# You can paste either:
#   1) Product URL: https://www.amazon.in/.../dp/<ASIN>/...
#   2) Review URL:  https://www.amazon.in/product-reviews/<ASIN>/
# Script auto-converts to the review URL format.
PRODUCT_URLS = [
    "https://www.amazon.in/product-reviews/B08CF3B7N1/",  # Example ASIN
    "https://www.amazon.in/boAt-Rockerz-255-Pro-Earphones/dp/B08TV2P1N8/ref=s9_acsd_al_ot_c2_x_1_t?_encoding=UTF8&pf_rd_m=A21TJRUUN4KGV&pf_rd_s=merchandised-search-13&pf_rd_r=NAFBPQBJJ1R9CCME9Y7X&pf_rd_p=cb70b9cc-e26c-4908-aa98-4738578adea3&pf_rd_t=&pf_rd_i=1388921031&th=1",  # Your provided product URL (auto-converted)
    "https://www.amazon.in/Zebronics-Wireless-Headphones-Playback-Controls/dp/B0GS8X6VX6/ref=lp_1388921031_1_2_sspa?keywords=Headphones&pf_rd_p=9e034799-55e2-4ab2-b0d0-eb42f95b2d05&pf_rd_r=NAFBPQBJJ1R9CCME9Y7X&aref=zPunYHcLgb&sp_csd=d2lkZ2V0TmFtZT1zcF9hcGJfZGVza3RvcF9icm93c2VfaW5saW5lX2F0Zg&th=1",
    "https://www.amazon.in/Bassheads-Earphones-Signature-Microphone-Integrated/dp/B0FM38916Y/ref=lp_1388921031_1_4?pf_rd_p=9e034799-55e2-4ab2-b0d0-eb42f95b2d05&pf_rd_r=NAFBPQBJJ1R9CCME9Y7X&sbo=RZvfv%2F%2FHxDF%2BO5021pAnSA%3D%3D&th=1",
    "https://www.amazon.in/OnePlus-Playback-Translation-Dual-Device-Connectivity/dp/B0FMDL81GS/ref=lp_1388921031_1_5?pf_rd_p=9e034799-55e2-4ab2-b0d0-eb42f95b2d05&pf_rd_r=NAFBPQBJJ1R9CCME9Y7X&sbo=RZvfv%2F%2FHxDF%2BO5021pAnSA%3D%3D&th=1",
    "https://www.amazon.in/Boult-Launched-Bluetooth-Headphones-Playtime/dp/B0DT9T945X/ref=lp_1388921031_1_6_sspa?keywords=Headphones&pf_rd_p=9e034799-55e2-4ab2-b0d0-eb42f95b2d05&pf_rd_r=NAFBPQBJJ1R9CCME9Y7X&aref=2z1FXHb19G&sp_csd=d2lkZ2V0TmFtZT1zcF9hcGJfZGVza3RvcF9icm93c2VfaW5saW5lX210Zg&th=1",
    "https://www.amazon.in/VarniADR-Wireless-Bluetooth-Headphones-Cushioned/dp/B0GSWSTBCT/ref=lp_1388921031_1_7_sspa?keywords=Headphones&pf_rd_p=9e034799-55e2-4ab2-b0d0-eb42f95b2d05&pf_rd_r=NAFBPQBJJ1R9CCME9Y7X&aref=aUqiP2nkgu&sp_csd=d2lkZ2V0TmFtZT1zcF9hcGJfZGVza3RvcF9icm93c2VfaW5saW5lX2J0Zg&psc=1",
    "https://www.amazon.in/OnePlus-Playback-Translation-Dual-Device-Connectivity/dp/B0FMDLD86P/ref=lp_1388921031_1_9?pf_rd_p=9e034799-55e2-4ab2-b0d0-eb42f95b2d05&pf_rd_r=NAFBPQBJJ1R9CCME9Y7X&sbo=RZvfv%2F%2FHxDF%2BO5021pAnSA%3D%3D&th=1",
    "https://www.amazon.in/boAt-Bassheads-Earphones-Signature-Microphone/dp/B0FHHFY22M/ref=lp_1388921031_1_10?pf_rd_p=9e034799-55e2-4ab2-b0d0-eb42f95b2d05&pf_rd_r=NAFBPQBJJ1R9CCME9Y7X&sbo=RZvfv%2F%2FHxDF%2BO5021pAnSA%3D%3D&th=1",
    # "https://www.amazon.in/product-reviews/B09X7CRKRZ/",  # Add more here
]

OUTPUT_FILE = "reviews_scraped.csv"
OUTPUT_MAIN = "reviews.csv"
MAX_PAGES   = 10      # Max review pages to scrape per product
DELAY_MIN   = 3       # Minimum seconds to wait between requests
DELAY_MAX   = 7       # Maximum seconds to wait between requests

# Realistic browser headers to reduce chance of being blocked
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/122.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "gzip, deflate, br",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Connection": "keep-alive",
}

# ── Scraping Functions ────────────────────────────────────────────────────────

def to_review_url(url):
    """
    Convert an Amazon product/review URL to canonical review URL format.
    Supports /dp/<ASIN>, /gp/product/<ASIN>, and /product-reviews/<ASIN>.
    Returns None when ASIN cannot be found.
    """
    raw = (url or "").strip()
    if not raw:
        return None

    if not raw.startswith(("http://", "https://")):
        raw = "https://" + raw

    parsed = urlparse(raw)
    if not parsed.netloc or "amazon." not in parsed.netloc.lower():
        return None

    path = parsed.path or ""
    asin_match = re.search(r"/product-reviews/([A-Z0-9]{10})(?:/|$)", path, re.IGNORECASE)
    if not asin_match:
        asin_match = re.search(r"/dp/([A-Z0-9]{10})(?:/|$)", path, re.IGNORECASE)
    if not asin_match:
        asin_match = re.search(r"/gp/product/([A-Z0-9]{10})(?:/|$)", path, re.IGNORECASE)

    if not asin_match:
        return None

    asin = asin_match.group(1).upper()
    return f"{parsed.scheme}://{parsed.netloc}/product-reviews/{asin}/?reviewerType=all_reviews"

def get_page(url):
    """
    Fetch a web page and return a BeautifulSoup object.
    Returns None if the request fails or Amazon blocks us.
    """
    try:
        response = requests.get(url, headers=HEADERS, timeout=15)
        if response.status_code != 200:
            print(f"  [!] Status code {response.status_code} for {url}")
            return None
        soup = BeautifulSoup(response.content, "html.parser")
        return soup
    except requests.RequestException as e:
        print(f"  [!] Request error: {e}")
        return None


def parse_reviews(soup):
    """
    Extract reviews from a single Amazon review page.
    Returns a list of dicts: {Review_Text, Rating, Verified, Date}
    """
    reviews = []

    # Each review is inside a div with this data attribute
    review_divs = soup.find_all("div", {"data-hook": "review"})

    for div in review_divs:
        # --- Review Text ---
        body_tag = div.find("span", {"data-hook": "review-body"})
        review_text = body_tag.get_text(strip=True) if body_tag else ""

        # --- Rating (extract number from "5.0 out of 5 stars") ---
        rating_tag = div.find("i", {"data-hook": "review-star-rating"})
        if not rating_tag:
            rating_tag = div.find("i", {"data-hook": "cmps-review-star-rating"})
        if rating_tag:
            rating_text = rating_tag.get_text(strip=True)   # e.g. "4.0 out of 5 stars"
            rating = float(rating_text.split(" ")[0])
        else:
            rating = None

        # --- Verified Purchase ---
        verified_tag = div.find("span", {"data-hook": "avp-badge"})
        verified = "Yes" if verified_tag else "No"

        # --- Review Date ---
        date_tag = div.find("span", {"data-hook": "review-date"})
        date = date_tag.get_text(strip=True) if date_tag else ""

        # Only add if we got actual text
        if review_text:
            reviews.append({
                "Review_Text": review_text,
                "Rating":      rating,
                "Verified":    verified,
                "Date":        date,
                "Label":       ""   # Will be filled manually or via rule-based helper
            })

    return reviews


def get_next_page_url(soup, base_url):
    """
    Find the 'Next page' link on an Amazon review page.
    Returns the full URL or None if no next page exists.
    """
    next_btn = soup.find("li", {"class": "a-last"})
    if next_btn:
        link = next_btn.find("a")
        if link and link.get("href"):
            return "https://www.amazon.in" + link["href"]
    return None


def scrape_product(base_url):
    """
    Scrape all review pages for a single product URL.
    Returns a list of review dicts.
    """
    all_reviews = []
    current_url = base_url
    page_num = 1

    print(f"\n[+] Scraping: {base_url}")

    while current_url and page_num <= MAX_PAGES:
        print(f"  Page {page_num} ...", end=" ")
        soup = get_page(current_url)

        if soup is None:
            print("FAILED — stopping this product.")
            break

        # Check if Amazon showed a CAPTCHA page
        if "Type the characters you see in this image" in soup.get_text():
            print("CAPTCHA detected — stopping.")
            break

        reviews = parse_reviews(soup)
        all_reviews.extend(reviews)
        print(f"got {len(reviews)} reviews (total: {len(all_reviews)})")

        # Move to next page
        current_url = get_next_page_url(soup, base_url)
        page_num += 1

        # Polite delay to avoid getting blocked
        sleep_time = random.uniform(DELAY_MIN, DELAY_MAX)
        print(f"  Waiting {sleep_time:.1f}s ...")
        time.sleep(sleep_time)

    return all_reviews


def save_to_csv(reviews, filename):
    """
    Save a list of review dicts to a CSV file.
    """
    if not reviews:
        print("[!] No reviews to save.")
        return

    fieldnames = ["Review_Text", "Rating", "Verified", "Date", "Label"]
    with open(filename, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(reviews)

    print(f"\n[✓] Saved {len(reviews)} reviews to '{filename}'")


def get_fallback_reviews():
    """
    Local fallback data used when live scraping is blocked.
    """
    return [
        {
            "Review_Text": "Excellent sound quality and battery life. Totally worth it.",
            "Rating": 5,
            "Verified": "Yes",
            "Date": "Fallback sample",
            "Label": "",
        },
        {
            "Review_Text": "Bad.",
            "Rating": 1,
            "Verified": "No",
            "Date": "Fallback sample",
            "Label": "",
        },
        {
            "Review_Text": "AMAZING AMAZING AMAZING!!! BUY NOW!!!",
            "Rating": 5,
            "Verified": "No",
            "Date": "Fallback sample",
            "Label": "",
        },
        {
            "Review_Text": "Comfortable fit and clear voice calls. Good for office work.",
            "Rating": 4,
            "Verified": "Yes",
            "Date": "Fallback sample",
            "Label": "",
        },
    ]


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    all_reviews = []

    for url in PRODUCT_URLS:
        review_url = to_review_url(url)
        if not review_url:
            print(f"\n[!] Could not find ASIN in URL: {url}")
            print("    Use an Amazon product URL or review URL.")
            continue

        if review_url != url:
            print(f"\n[i] Converted URL -> {review_url}")

        product_reviews = scrape_product(review_url)
        all_reviews.extend(product_reviews)

    if not all_reviews:
        print("\n[!] Live scraping returned 0 reviews. Amazon may have blocked requests.")
        print("[!] Using local fallback reviews so the project can continue.")
        all_reviews = get_fallback_reviews()

    save_to_csv(all_reviews, OUTPUT_FILE)
    save_to_csv(all_reviews, OUTPUT_MAIN)

    print("\nIf Amazon blocks requests, try:")
    print("  1. Rotate User-Agent headers")
    print("  2. Increase request delay")
    print("  3. Use fewer pages per run")
    print("  4. Use provided fallback/sample data")
    print("\nDone! Next step: label the 'Label' column (0=genuine, 1=fake),")
    print("or use utils.py rule_based_label() to auto-label, then run train_model.py.")


if __name__ == "__main__":
    main()
