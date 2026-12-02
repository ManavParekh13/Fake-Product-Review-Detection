import pytest

from real_model import MODEL_FILE, build_pipeline, load_model, load_model_card, predict_one

HUMANISH = (
    "I bought these for my daughter. The left earbud stopped charging after a month, "
    "and support took two weeks to reply, though they did replace it."
)


@pytest.fixture(scope="module")
def model():
    return load_model()


def test_model_file_is_in_repo():
    assert MODEL_FILE.exists()


def test_predict_one_shape(model):
    out = predict_one(model, HUMANISH)
    assert out["label"] in {"fake", "genuine"}
    assert 0.0 <= out["fake_probability"] <= 1.0
    assert (out["label"] == "fake") == (out["fake_probability"] >= 0.5)
    assert 0 < len(out["top_terms"]) <= 5
    for t in out["top_terms"]:
        assert set(t) == {"term", "weight"}
        # every explanation term must come from the text itself
        assert all(word in HUMANISH.lower() for word in t["term"].split())


def test_explanations_sorted_by_strength(model):
    weights = [abs(t["weight"]) for t in predict_one(model, HUMANISH)["top_terms"]]
    assert weights == sorted(weights, reverse=True)


def test_empty_and_unknown_text(model):
    for text in ["", "!!! ??? 123", "zxqv wplk"]:
        out = predict_one(model, text)
        assert 0.0 <= out["fake_probability"] <= 1.0
        assert out["top_terms"] == []
        assert out["known_terms"] == 0


def test_very_long_text(model):
    out = predict_one(model, HUMANISH * 500)
    assert 0.0 <= out["fake_probability"] <= 1.0


def test_model_card_matches_model():
    card = load_model_card()
    assert card["test_rows"] > 1000
    assert 0.5 < card["test_metrics"]["Accuracy"] <= 1.0
    assert "computer-generated" in card["label_meaning"]


def test_pipeline_learns_a_toy_task():
    texts = ["great sound quality battery", "terrible broken returned refund"] * 20
    y = [0, 1] * 20
    pipe = build_pipeline("lr").fit(texts, y)
    assert list(pipe.predict(["battery sound great", "broken refund"])) == [0, 1]
    assert predict_one(pipe, "broken refund")["label"] == "fake"


def test_unknown_kind_rejected():
    with pytest.raises(ValueError):
        build_pipeline("svm")
