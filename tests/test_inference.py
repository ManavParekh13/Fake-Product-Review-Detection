import numpy as np
import pytest

from inference import load_artifacts, predict_texts_with_details

SAMPLE = "Sound is clear and the battery lasts all day. Cushions could be softer."


@pytest.fixture(scope="module")
def lr():
    model, vectorizer, _ = load_artifacts(model_choice="lr")
    return model, vectorizer


def _check(labels, confidence, fake_prob, n):
    assert len(labels) == n
    assert set(np.unique(labels)) <= {0, 1}
    assert confidence is not None and fake_prob is not None
    assert np.all((fake_prob >= 0) & (fake_prob <= 1))
    assert np.all((confidence >= 0.5) & (confidence <= 1))


def test_returns_label_and_probability_for_sample(lr):
    labels, confidence, fake_prob = predict_texts_with_details([SAMPLE], *lr)
    _check(labels, confidence, fake_prob, 1)


def test_empty_input_still_returns_a_prediction(lr):
    labels, confidence, fake_prob = predict_texts_with_details([""], *lr)
    _check(labels, confidence, fake_prob, 1)


def test_very_long_input(lr):
    labels, confidence, fake_prob = predict_texts_with_details([SAMPLE * 2000], *lr)
    _check(labels, confidence, fake_prob, 1)


def test_batch(lr):
    labels, confidence, fake_prob = predict_texts_with_details([SAMPLE, "Bad.", "WOW WOW WOW!!!"], *lr)
    _check(labels, confidence, fake_prob, 3)


def test_missing_model_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_artifacts(model_path=str(tmp_path / "nope.pkl"))
