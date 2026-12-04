import subprocess
import sys

import pytest

import app as app_module
import url_scan

R1 = "These are great. The battery lasts forever and noise cancellation is excellent for the price."
R2 = "I purchased this for my son's 3rd birthday. He loves it! He loves to throw it around the house."
REVIEW_PAGE = f"""<html><head><title>Shop</title><script>var x = "{R1}";</script></head><body>
<div class="product-description"><p>A long product description that is definitely not a customer review at all.</p></div>
<div data-hook="review"><span data-hook="review-body">{R1}</span><span>Helpful</span></div>
<div data-hook="review"><span data-hook="review-body">{R2}</span></div>
<div data-hook="review"><span data-hook="review-body">{R2}</span></div>
<div class="cookie-banner review">We use cookies to improve your experience on this site, accept?</div>
</body></html>"""


@pytest.fixture()
def client(monkeypatch):
    for var in ("ENABLE_URL_SCAN", "RENDER", "SPACE_ID"):
        monkeypatch.delenv(var, raising=False)
    app_module.app.config["TESTING"] = True
    return app_module.app.test_client()


# ── batch ─────────────────────────────────────────────────────────────────────

def test_batch_with_list(client):
    res = client.post("/api/predict-batch", json={"reviews": [R1, R2, "too short", "x" * 5001]})
    assert res.status_code == 200
    body = res.get_json()
    s = body["summary"]
    assert s["analyzed"] == 2
    assert s["skipped"] == {"too_short": 1, "too_long": 1}
    probs = [r["fake_probability"] for r in body["results"]]
    assert s["looks_generated"] == sum(p >= 0.5 for p in probs)
    assert s["strongly_generated"] == sum(p >= 0.8 for p in probs)
    assert s["mean_probability"] == pytest.approx(sum(probs) / 2, abs=1e-4)
    assert [r["text"] for r in body["results"]] == [R1, R2]
    for r in body["results"]:
        assert len(r["top_terms"]) <= 3
        assert r["label"] == ("fake" if r["fake_probability"] >= 0.5 else "genuine")


def test_batch_matches_single_prediction(client):
    single = client.post("/api/predict", json={"text": R2}).get_json()["result"]["fake_probability"]
    batch = client.post("/api/predict-batch", json={"reviews": [R2]}).get_json()["results"][0]["fake_probability"]
    assert single == batch


@pytest.mark.parametrize(
    "blob, expected",
    [
        (f"{R1}\n\n{R2}", [R1, R2]),
        (f"{R1}\r\n   \r\n{R2}\n\n\n", [R1, R2]),
        (f"{R1}\n{R2}", [R1, R2]),  # no blank lines: one review per line
        (f"{R1}\nstill the same review\n\n{R2}", [R1 + " still the same review", R2]),
    ],
)
def test_split_reviews(blob, expected):
    assert app_module.split_reviews(blob) == expected


def test_batch_with_text_blob(client):
    res = client.post("/api/predict-batch", json={"text": f"{R1}\n\nJohn D.\n\n{R2}"})
    assert res.status_code == 200
    assert res.get_json()["summary"]["analyzed"] == 2
    assert res.get_json()["summary"]["skipped"]["too_short"] == 1


@pytest.mark.parametrize(
    "payload, message",
    [
        ([R1], "JSON object"),
        ({}, "reviews"),
        ({"reviews": R1}, "list of strings"),
        ({"reviews": [R1, 5]}, "list of strings"),
        ({"reviews": [R1] * 51}, "At most 50"),
        ({"reviews": ["short", "tiny"]}, "No reviews"),
        ({"text": "   "}, "No reviews"),
    ],
)
def test_batch_rejects_bad_input(client, payload, message):
    res = client.post("/api/predict-batch", json=payload)
    assert res.status_code == 400
    assert message in res.get_json()["error"]


def test_batch_of_fifty_long_reviews_fits_body_limit(client):
    res = client.post("/api/predict-batch", json={"reviews": [R1 * 50] * 50})  # ~240 KB
    assert res.status_code == 200
    assert res.get_json()["summary"]["analyzed"] == 50


# ── URL analysis switch ───────────────────────────────────────────────────────

def test_url_scan_off_by_default(client):
    assert client.get("/api/config").get_json()["url_scan"] is False
    res = client.post("/api/analyze-url", json={"url": "https://example.com"})
    assert res.status_code == 404
    assert "own computer" in res.get_json()["error"]


@pytest.mark.parametrize("host_var", ["RENDER", "SPACE_ID"])
def test_url_scan_forced_off_on_hosting_platforms(client, monkeypatch, host_var):
    monkeypatch.setenv("ENABLE_URL_SCAN", "1")
    monkeypatch.setenv(host_var, "true")
    assert client.get("/api/config").get_json()["url_scan"] is False
    assert client.post("/api/analyze-url", json={"url": "https://example.com"}).status_code == 404


def test_render_blueprint_does_not_enable_url_scan():
    from pathlib import Path

    blueprint = (Path(app_module.BASE_DIR) / "render.yaml").read_text(encoding="utf-8")
    assert "ENABLE_URL_SCAN" not in blueprint or "value: \"0\"" in blueprint


def test_scraper_not_imported_when_off():
    code = "import app, sys; print('url_scan' in sys.modules, 'bs4' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         cwd=str(app_module.BASE_DIR), env={**__import__("os").environ, "ENABLE_URL_SCAN": ""})
    assert out.stdout.strip().splitlines()[-1] == "False False", out.stderr


@pytest.fixture()
def url_client(client, monkeypatch):
    monkeypatch.setenv("ENABLE_URL_SCAN", "1")
    return client


def test_url_scan_success_with_mocked_fetch(url_client, monkeypatch):
    seen = {}

    def fake_fetch(url):
        seen["url"] = url
        return REVIEW_PAGE

    monkeypatch.setattr(url_scan, "fetch_html", fake_fetch)
    assert url_client.get("/api/config").get_json()["url_scan"] is True
    res = url_client.post("/api/analyze-url", json={"url": "https://shop.example/p/1"})
    assert res.status_code == 200
    body = res.get_json()
    assert seen["url"] == "https://shop.example/p/1"
    assert body["source"] == "https://shop.example/p/1"
    assert [r["text"] for r in body["results"]] == [R1, R2]
    assert body["summary"]["analyzed"] == 2


def test_url_scan_page_without_reviews(url_client, monkeypatch):
    monkeypatch.setattr(url_scan, "fetch_html", lambda url: "<html><p>Just a description, nothing else here.</p></html>")
    res = url_client.post("/api/analyze-url", json={"url": "https://shop.example/p/1"})
    assert res.status_code == 422
    assert "Many reviews" in res.get_json()["error"]


def test_url_scan_reports_captcha_page(url_client, monkeypatch):
    page = "<html><title>Amazon.com</title><form action='/errors/validateCaptcha'>Type the characters</form></html>"
    monkeypatch.setattr(url_scan, "fetch_html", lambda url: page)
    res = url_client.post("/api/analyze-url", json={"url": "https://www.amazon.com/dp/X"})
    assert res.status_code == 502
    assert "CAPTCHA" in res.get_json()["error"]


@pytest.mark.parametrize(
    "url, status",
    [
        ("ftp://example.com/file", 400),
        ("javascript:alert(1)", 400),
        ("not a url", 400),
        ("https://user:pass@example.com/", 400),
        ("http://example.com:8080/", 400),
        ("http://127.0.0.1/", 403),
        ("http://localhost/", 403),
        ("http://10.0.0.5/", 403),
        ("http://192.168.1.1/", 403),
        ("http://169.254.169.254/latest/meta-data/", 403),
        ("http://[::1]/", 403),
    ],
)
def test_url_scan_blocks_bad_and_internal_urls(url_client, url, status):
    res = url_client.post("/api/analyze-url", json={"url": url})
    assert res.status_code == status, res.get_json()


def test_url_scan_rejects_bad_payload(url_client):
    assert url_client.post("/api/analyze-url", json={"url": 5}).status_code == 400
    assert url_client.post("/api/analyze-url", json={"url": "https://a.example/" + "x" * 2100}).status_code == 400


# ── url_scan helpers ──────────────────────────────────────────────────────────

def test_extract_reviews_keeps_only_review_elements():
    reviews = url_scan.extract_reviews(REVIEW_PAGE)
    assert reviews == [R1, R2]  # no description, no script text, no duplicate, no cookie banner


def test_extract_reviews_respects_limit():
    page = "".join(f'<p itemprop="reviewBody">Review number {i} says the sound quality is decent.</p>' for i in range(80))
    assert len(url_scan.extract_reviews(page, max_reviews=50)) == 50


def test_fetch_rechecks_redirect_targets(monkeypatch):
    """A public URL that redirects to an internal address must be refused before it is fetched."""
    real_getaddrinfo = url_scan.socket.getaddrinfo

    def fake_getaddrinfo(host, port, *args, **kwargs):
        if host == "public.example":  # pretend this name resolves to a public address
            return [(2, 1, 6, "", ("93.184.216.34", port))]
        return real_getaddrinfo(host, port, *args, **kwargs)

    requested = []

    class RedirectToInternal:
        is_redirect = True
        headers = {"Location": "http://127.0.0.1/admin"}

        def close(self):
            pass

    def fake_get(self, url, **kwargs):
        requested.append(url)
        return RedirectToInternal()

    monkeypatch.setattr(url_scan.socket, "getaddrinfo", fake_getaddrinfo)
    monkeypatch.setattr(url_scan.requests.Session, "get", fake_get)
    with pytest.raises(url_scan.UrlScanError) as exc:
        url_scan.fetch_html("https://public.example/")
    assert exc.value.status == 403
    assert requested == ["https://public.example/"]  # the internal address was never requested
