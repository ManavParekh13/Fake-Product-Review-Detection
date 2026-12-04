import inspect

import pytest

import app as app_module

REVIEW = "These are great. The battery lasts forever and noise cancellation is excellent for the price."


@pytest.fixture()
def client():
    assert app_module.STARTUP_ERROR is None, app_module.STARTUP_ERROR
    app_module.app.config["TESTING"] = True
    return app_module.app.test_client()


def test_index_serves_page(client):
    res = client.get("/")
    assert res.status_code == 200
    assert b"Fake Review Detector" in res.data
    assert res.headers["X-Content-Type-Options"] == "nosniff"
    assert "default-src 'self'" in res.headers["Content-Security-Policy"]


@pytest.mark.parametrize("path", ["/health", "/api/health"])
def test_health(client, path):
    res = client.get(path)
    assert res.status_code == 200
    body = res.get_json()
    assert body["status"] == "ok"
    assert body["model"] == "ok"
    assert body["db"] == "n/a"
    assert body["version"].startswith(app_module.APP_VERSION)


def test_health_reports_failure(client, monkeypatch):
    monkeypatch.setattr(app_module, "STARTUP_ERROR", "FileNotFoundError: x")
    res = client.get("/health")
    assert res.status_code == 503
    assert res.get_json()["status"] == "error"


def test_version_includes_commit(monkeypatch):
    monkeypatch.setenv("RENDER_GIT_COMMIT", "abcdef1234567")
    assert app_module._version() == f"{app_module.APP_VERSION}+abcdef1"


def test_model_info(client):
    body = client.get("/api/model").get_json()
    assert body["test_rows"] > 1000
    assert "computer-generated" in body["label_meaning"]


def test_predict_returns_probability_and_explanation(client):
    res = client.post("/api/predict", json={"text": REVIEW})
    assert res.status_code == 200
    result = res.get_json()["result"]
    assert result["label"] in {"fake", "genuine"}
    assert 0 <= result["fake_probability"] <= 1
    assert 0 < len(result["top_terms"]) <= 6
    assert result["low_information"] is False


def test_predict_flags_low_information_text(client):
    res = client.post("/api/predict", json={"text": "zzzz qqqq xxxx wwww vvvv"})
    assert res.status_code == 200
    assert res.get_json()["result"]["low_information"] is True


def test_predict_accepts_max_length(client):
    text = ("good sound " * 600)[:5000]
    assert client.post("/api/predict", json={"text": text}).status_code == 200


@pytest.mark.parametrize(
    "payload, message",
    [
        ({}, "string"),
        ({"text": None}, "string"),
        ({"text": 123}, "string"),
        ({"text": "too short"}, "at least"),
        ({"text": "      padded but short       "}, "at least"),
        ({"text": "x" * 5001}, "longer"),
    ],
)
def test_predict_rejects_bad_input(client, payload, message):
    res = client.post("/api/predict", json=payload)
    assert res.status_code == 400
    assert message in res.get_json()["error"]


def test_predict_rejects_non_object_json(client):
    assert client.post("/api/predict", json=["a"]).status_code == 400
    assert client.post("/api/predict", data="not json", content_type="application/json").status_code == 400


def test_oversized_body_rejected(client):
    # limit is 256 KB so that 50 reviews fit in one batch request
    res = client.post("/api/predict", data="x" * (300 * 1024), content_type="application/json")
    assert res.status_code == 413
    assert res.get_json()["success"] is False


def test_predict_requires_post(client):
    assert client.get("/api/predict").status_code == 405


def test_unknown_route_is_json_404(client):
    res = client.get("/api/does-not-exist")
    assert res.status_code == 404
    assert res.get_json()["success"] is False


def test_app_module_has_no_scraping_code():
    """Scraping lives in url_scan.py, which app.py imports only when URL analysis is switched on."""
    src = inspect.getsource(app_module)
    assert "import requests" not in src
    assert "urlopen" not in src
    assert "BeautifulSoup" not in src


def test_model_path_is_fixed():
    """app.py must only unpickle the repo's own model file, never a path from the request."""
    from real_model import MODEL_FILE

    assert app_module.MODEL_FILE == MODEL_FILE
    assert MODEL_FILE.parent.name == "models"
