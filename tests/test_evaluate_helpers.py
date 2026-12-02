import numpy as np

from evaluate import cm_lines, length_only_model, metrics


def test_metrics_perfect_and_auc():
    m = metrics([0, 1, 1, 0], [0, 1, 1, 0], [0.1, 0.9, 0.8, 0.2])
    assert m["Accuracy"] == m["F1"] == m["ROC AUC"] == 1.0


def test_metrics_without_scores_has_nan_auc():
    assert np.isnan(metrics([0, 1], [0, 0])["ROC AUC"])


def test_confusion_matrix_lines():
    lines = cm_lines([0, 0, 1, 1], [0, 1, 1, 1])
    assert lines[2] == "| Actual genuine | 1 | 1 |"
    assert lines[3] == "| Actual fake | 0 | 2 |"


def test_length_only_model_uses_length():
    texts = ["short"] * 10 + ["a much much longer review text " * 5] * 10
    y = [0] * 10 + [1] * 10
    model = length_only_model().fit(texts, y)
    assert list(model.predict(["tiny", "another very long review " * 6])) == [0, 1]
