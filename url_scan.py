"""
url_scan.py
-----------
Product-URL analysis: fetch one product page, pull out the review texts, and score them.

LOCAL USE ONLY. app.py enables this only when ENABLE_URL_SCAN=1 is set and the app is not
running on a hosting platform (Render / Hugging Face). Scraping store pages from a public
server breaks their terms of service and gets the server's IP blocked, and a public
"fetch any URL" endpoint is a server-side request forgery (SSRF) risk.

Safety measures, even locally:
  * http / https only, ports 80 and 443 only;
  * the host must resolve to public IP addresses only (no localhost, private ranges,
    link-local / cloud metadata addresses), checked again on every redirect;
  * at most 3 redirects, 15 s timeout, 3 MB response limit, HTML only.
Known gap: DNS can change between the check and the request (DNS rebinding). That is
acceptable for a tool that only runs on your own machine, and is one more reason it stays off
on the public server.
"""

import ipaddress
import re
import socket
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

MAX_REVIEWS = 50
MAX_BYTES = 3 * 1024 * 1024
TIMEOUT = 15
MAX_REDIRECTS = 3
ALLOWED_PORTS = {None, 80, 443}
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)

REVIEW_SELECTORS = [
    '[data-hook="review-body"]',
    '[itemprop="reviewBody"]',
    ".review-text",
    ".review-content",
    ".review-description",
    ".customer-review",
    ".review",
    '[class*="review"] p',
    '[id*="review"] p',
]
NOISE_FRAGMENTS = [
    "cookie", "privacy policy", "terms of use", "javascript", "sign in",
    "add to cart", "buy now", "helpful", "report abuse",
]


class UrlScanError(Exception):
    """A problem the user can fix (bad URL, blocked host, page without reviews). Has an HTTP status."""

    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


def normalize(text):
    return re.sub(r"\s+", " ", str(text or "")).strip()


def check_url(url):
    """Raise UrlScanError unless `url` is http(s) on a standard port and resolves only to public IPs."""
    try:
        parsed = urlparse(url)
        port = parsed.port
    except ValueError:
        raise UrlScanError("That is not a valid URL")
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise UrlScanError("Use a full http:// or https:// product URL")
    if parsed.username or parsed.password:
        raise UrlScanError("URLs with a username or password are not allowed")
    if port not in ALLOWED_PORTS:
        raise UrlScanError("Only the standard web ports (80, 443) are allowed")

    try:
        infos = socket.getaddrinfo(parsed.hostname, port or (443 if parsed.scheme == "https" else 80))
    except socket.gaierror:
        raise UrlScanError(f"Could not find the host {parsed.hostname}")
    for info in infos:
        ip = ipaddress.ip_address(info[4][0].split("%")[0])
        if not ip.is_global:
            raise UrlScanError("That address points to a private or local network, which is not allowed", 403)


def fetch_html(url):
    """Fetch a page with the checks above. Returns the HTML text."""
    session = requests.Session()
    headers = {"User-Agent": USER_AGENT, "Accept-Language": "en-US,en;q=0.9", "Accept": "text/html"}
    for _ in range(MAX_REDIRECTS + 1):
        check_url(url)
        try:
            resp = session.get(url, headers=headers, timeout=TIMEOUT, allow_redirects=False, stream=True)
        except requests.RequestException as exc:
            raise UrlScanError(f"Could not fetch the page ({type(exc).__name__})", 502)
        if resp.is_redirect:
            url = urljoin(url, resp.headers.get("Location", ""))
            resp.close()
            continue
        if resp.status_code != 200:
            resp.close()
            hint = " The store probably blocked the request." if resp.status_code in (403, 429, 503) else ""
            raise UrlScanError(f"The site answered HTTP {resp.status_code}.{hint}", 502)
        if "html" not in resp.headers.get("Content-Type", "").lower():
            resp.close()
            raise UrlScanError("That URL is not an HTML page", 422)
        body = b""
        for chunk in resp.iter_content(64 * 1024):
            body += chunk
            if len(body) > MAX_BYTES:
                resp.close()
                raise UrlScanError("The page is too large (over 3 MB)", 422)
        return body.decode(resp.encoding or "utf-8", errors="replace")
    raise UrlScanError("Too many redirects", 502)


BOT_WALL_MARKERS = ("captcha", "are you a robot", "robot check", "verify you are human", "access denied")


def looks_like_bot_wall(html):
    """True if the page is a CAPTCHA / bot check instead of the product page. We do not try to get past these."""
    lowered = html[:200_000].lower()
    return any(m in lowered for m in BOT_WALL_MARKERS)


def is_review_like(text):
    if len(text) < 25 or len(text) > 2000:
        return False
    lowered = text.lower()
    if any(f in lowered for f in NOISE_FRAGMENTS):
        return False
    return sum(ch.isalpha() for ch in text) >= 15


def extract_reviews(html, max_reviews=MAX_REVIEWS):
    """Review texts found in review-specific elements. No guessing from generic paragraphs:
    product descriptions are not reviews, and scoring them would be misleading."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()

    found, seen = [], set()
    for selector in REVIEW_SELECTORS:
        for node in soup.select(selector):
            text = normalize(node.get_text(" ", strip=True))
            key = text.lower()
            if key in seen or not is_review_like(text):
                continue
            # skip a container whose text is already covered by a review we kept
            if any(key in s or s in key for s in seen):
                continue
            seen.add(key)
            found.append(text)
            if len(found) >= max_reviews:
                return found
    return found
