import pytest

import app as app_module


@pytest.fixture()
def client():
    assert app_module.STARTUP_ERROR is None, app_module.STARTUP_ERROR
    app_module.app.config["TESTING"] = True
    return app_module.app.test_client()


def test_index_serves_html(client):
    res = client.get("/")
    assert res.status_code == 200
    assert b"<" in res.data


def test_api_health(client):
    res = client.get("/api/health")
    assert res.status_code == 200
    assert res.get_json()["ok"] is True


def test_analyze_text_returns_verdict(client):
    res = client.post("/api/analyze-text", json={"review_text": "Clear sound and good battery life.", "rating": 4})
    assert res.status_code == 200
    body = res.get_json()
    assert body["success"] is True
    result = body["result"]
    assert isinstance(result["isFake"], bool)
    assert 0 <= result["confidence"] <= 100
    assert isinstance(result["signals"], list)


@pytest.mark.parametrize(
    "payload, message",
    [
        ({}, "required"),
        ({"review_text": "   "}, "required"),
        ({"review_text": 123}, "string"),
        ({"review_text": "x" * 5001}, "longer"),
        ({"review_text": "fine text here", "rating": 9}, "rating"),
        ({"review_text": "fine text here", "rating": "abc"}, "rating"),
        ({"review_text": "fine text here", "verified": "maybe"}, "verified"),
    ],
)
def test_analyze_text_rejects_bad_input(client, payload, message):
    res = client.post("/api/analyze-text", json=payload)
    assert res.status_code == 400
    assert message in res.get_json()["error"]


def test_analyze_text_rejects_non_object_json(client):
    res = client.post("/api/analyze-text", json=["a", "b"])
    assert res.status_code == 400


def test_oversized_body_rejected(client):
    res = client.post("/api/analyze-text", data="x" * (70 * 1024), content_type="application/json")
    assert res.status_code == 413


def test_model_paths_are_inside_repo():
    """app.py must only unpickle the repo's own artifacts, never a path from the request."""
    import inspect

    src = inspect.getsource(app_module._load_model_artifacts)
    assert "BASE_DIR" in src
    assert "request" not in src
