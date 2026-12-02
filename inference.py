"""
inference.py
------------
Reusable inference script for future predictions.

By default it uses the model trained on real, source-labelled data
(models/review_classifier.joblib: "fake" = machine-generated). `--model lr` / `--model nb`
use the original rule-label models, which only copy the hand-written rules.

Examples:
    python inference.py --text "Sound quality is great and battery lasts all day"
    python inference.py --input-csv new_reviews.csv --text-column Review_Text
    python inference.py --input-csv new_reviews.csv --output-csv scored_reviews.csv --model nb
"""

import argparse
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from preprocess import preprocess_text


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODELS = {
    "lr": str(BASE_DIR / "model_lr.pkl"),
    "nb": str(BASE_DIR / "model_nb.pkl"),
}
DEFAULT_VECTORIZER = str(BASE_DIR / "tfidf_vectorizer.pkl")


def _extract_fake_probabilities(model, probabilities):
    """Return probability of label=1 (fake) when class mapping is available."""
    classes = getattr(model, "classes_", None)
    if classes is None:
        return None

    classes = list(classes)
    if 1 in classes:
        return probabilities[:, classes.index(1)]

    # Fallback for binary estimators that expose two columns but no class labels.
    if probabilities.ndim == 2 and probabilities.shape[1] == 2:
        return probabilities[:, 1]

    return None


def load_artifacts(model_choice="lr", model_path=None, vectorizer_path=DEFAULT_VECTORIZER):
    """Load model and vectorizer from disk."""
    if model_path is None:
        model_path = DEFAULT_MODELS[model_choice]

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model file not found: '{model_path}'. Run train_model.py first."
        )
    if not os.path.exists(vectorizer_path):
        raise FileNotFoundError(
            f"Vectorizer file not found: '{vectorizer_path}'. Run train_model.py first."
        )

    with open(model_path, "rb") as f:
        model = pickle.load(f)
    with open(vectorizer_path, "rb") as f:
        vectorizer = pickle.load(f)

    return model, vectorizer, model_path


def predict_texts(texts, model, vectorizer):
    """Predict labels for a list of raw review texts."""
    pred_labels, confidence, _ = predict_texts_with_details(texts, model, vectorizer)
    return pred_labels, confidence


def predict_texts_with_details(texts, model, vectorizer):
    """Predict labels and return both confidence and fake-class probability."""
    cleaned = [preprocess_text(str(text)) for text in texts]
    features = vectorizer.transform(cleaned)

    pred_labels = model.predict(features).astype(int)

    confidence = None
    fake_probabilities = None
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(features)
        fake_probabilities = _extract_fake_probabilities(model, probabilities)
        if fake_probabilities is not None:
            confidence = np.where(pred_labels == 1, fake_probabilities, 1.0 - fake_probabilities)
        else:
            confidence = np.max(probabilities, axis=1)

    return pred_labels, confidence, fake_probabilities


def run_real_model(args):
    from real_model import load_model, predict_one

    model = load_model()
    if args.text:
        out = predict_one(model, args.text)
        print("=" * 60)
        print(f"Text       : {args.text}")
        print(f"Prediction : {'MACHINE-GENERATED' if out['label'] == 'fake' else 'HUMAN-WRITTEN'}")
        print(f"P(generated): {out['fake_probability'] * 100:.1f}%")
        for t in out["top_terms"]:
            print(f"  {t['term']:<25} {t['weight']:+.3f}")
        return

    df = pd.read_csv(args.input_csv)
    if args.text_column not in df.columns:
        raise ValueError(f"Column '{args.text_column}' not found. Available columns: {list(df.columns)}")
    probs = model.predict_proba(df[args.text_column].fillna("").astype(str))[:, 1]
    df["Pred_Label"] = (probs >= 0.5).astype(int)
    df["Pred_Class"] = np.where(df["Pred_Label"] == 1, "GENERATED", "HUMAN")
    df["Pred_Prob_Generated"] = np.round(probs * 100, 2)
    output_csv = args.output_csv or str(Path(args.input_csv).with_name(f"{Path(args.input_csv).stem}_predicted.csv"))
    df.to_csv(output_csv, index=False)
    print(f"Saved {len(df)} predictions to {output_csv}")
    print(df["Pred_Class"].value_counts().to_string())


def run_single_text_prediction(text, model, vectorizer):
    pred_labels, confidence = predict_texts([text], model, vectorizer)

    label = "FAKE" if int(pred_labels[0]) == 1 else "GENUINE"
    print("=" * 60)
    print("Single Review Prediction")
    print("=" * 60)
    print(f"Text      : {text}")
    print(f"Prediction: {label} ({int(pred_labels[0])})")
    if confidence is not None:
        print(f"Confidence: {float(confidence[0]) * 100:.2f}%")


def run_csv_prediction(input_csv, output_csv, text_column, model, vectorizer):
    if not os.path.exists(input_csv):
        raise FileNotFoundError(f"Input CSV not found: '{input_csv}'")

    df = pd.read_csv(input_csv)
    if text_column not in df.columns:
        raise ValueError(
            f"Column '{text_column}' not found in {input_csv}. "
            f"Available columns: {list(df.columns)}"
        )

    pred_labels, confidence = predict_texts(df[text_column].fillna(""), model, vectorizer)

    df["Pred_Label"] = pred_labels
    df["Pred_Class"] = np.where(df["Pred_Label"] == 1, "FAKE", "GENUINE")
    if confidence is not None:
        df["Pred_Confidence"] = np.round(confidence * 100, 2)

    df.to_csv(output_csv, index=False)

    print("=" * 60)
    print("Batch Prediction Complete")
    print("=" * 60)
    print(f"Input file : {input_csv}")
    print(f"Output file: {output_csv}")
    print("Prediction counts:")
    print(df["Pred_Class"].value_counts().to_string())


def parse_args():
    parser = argparse.ArgumentParser(
        description="Use saved fake-review model artifacts for future predictions."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--text", type=str, help="Single review text to classify")
    mode.add_argument("--input-csv", type=str, help="CSV file containing reviews to classify")

    parser.add_argument(
        "--text-column",
        type=str,
        default="Review_Text",
        help="Column containing review text when using --input-csv (default: Review_Text)",
    )
    parser.add_argument(
        "--output-csv",
        type=str,
        help="Where to save batch predictions (default: <input>_predicted.csv)",
    )
    parser.add_argument(
        "--model",
        choices=["real", "lr", "nb"],
        default="real",
        help="real = model trained on public labelled data (default); lr / nb = original rule-label models",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        help="Custom path to a pickled model file",
    )
    parser.add_argument(
        "--vectorizer-path",
        type=str,
        default=DEFAULT_VECTORIZER,
        help="Path to pickled TF-IDF vectorizer (default: tfidf_vectorizer.pkl)",
    )

    return parser.parse_args()


def main():
    args = parse_args()
    if args.model == "real" and not args.model_path:
        run_real_model(args)
        return

    model, vectorizer, model_path = load_artifacts(
        model_choice=args.model,
        model_path=args.model_path,
        vectorizer_path=args.vectorizer_path,
    )
    print(f"[+] Loaded model: {model_path}")
    print(f"[+] Loaded vectorizer: {args.vectorizer_path}")

    if args.text:
        run_single_text_prediction(args.text, model, vectorizer)
        return

    input_path = Path(args.input_csv)
    output_csv = args.output_csv
    if not output_csv:
        output_csv = str(input_path.with_name(f"{input_path.stem}_predicted.csv"))

    run_csv_prediction(args.input_csv, output_csv, args.text_column, model, vectorizer)


if __name__ == "__main__":
    main()
