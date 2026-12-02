"""
real_model.py
-------------
The model trained on public, source-labelled data (see review_datasets.py), and helpers to
load it and explain a prediction.

The whole pipeline (TF-IDF + classifier) is one scikit-learn object, so the vectorizer is
always fitted on training data only and can never see the test set.
"""

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from preprocess import preprocess_text

MODEL_DIR = Path(__file__).resolve().parent / "models"
MODEL_FILE = MODEL_DIR / "review_classifier.joblib"
MODEL_CARD = MODEL_DIR / "model_card.json"
RANDOM_STATE = 42


def build_pipeline(kind: str = "lr") -> Pipeline:
    tfidf = TfidfVectorizer(
        preprocessor=preprocess_text,
        ngram_range=(1, 2),
        min_df=2,
        max_features=50_000,
        sublinear_tf=True,
    )
    if kind == "lr":
        clf = LogisticRegression(C=1.0, max_iter=2000, random_state=RANDOM_STATE)
    elif kind == "nb":
        clf = MultinomialNB()
    else:
        raise ValueError(f"unknown model kind: {kind}")
    return Pipeline([("tfidf", tfidf), ("clf", clf)])


def save_model(pipeline: Pipeline, card: dict) -> None:
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(pipeline, MODEL_FILE, compress=3)
    MODEL_CARD.write_text(json.dumps(card, indent=2), encoding="utf-8")


def load_model(path: Path = MODEL_FILE) -> Pipeline:
    """Load the repo's own model file. Never call this with a path that came from a user."""
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found. Run `python evaluate.py --save-model` first.")
    return joblib.load(path)


def load_model_card(path: Path = MODEL_CARD) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8")) if Path(path).exists() else {}


def predict_one(pipeline: Pipeline, text: str, top_k: int = 5) -> dict:
    """Probability that `text` is computer-generated, plus the terms that pushed the score most.

    For Logistic Regression each term's contribution is its TF-IDF weight in this text times
    the model coefficient. Positive pushes towards "fake", negative towards "genuine".
    """
    tfidf = pipeline.named_steps["tfidf"]
    clf = pipeline.named_steps["clf"]
    features = tfidf.transform([text])
    fake_prob = float(clf.predict_proba(features)[0, list(clf.classes_).index(1)])

    terms = []
    if hasattr(clf, "coef_"):
        row = features.tocsr()
        idx, vals = row.indices, row.data
        contrib = vals * clf.coef_[0, idx]
        names = tfidf.get_feature_names_out()
        order = np.argsort(-np.abs(contrib))[:top_k]
        terms = [
            {"term": str(names[idx[i]]), "weight": round(float(contrib[i]), 4)}
            for i in order
            if contrib[i] != 0
        ]

    return {
        "label": "fake" if fake_prob >= 0.5 else "genuine",
        "fake_probability": round(fake_prob, 4),
        "top_terms": terms,
        "known_terms": int(features.nnz),
    }
