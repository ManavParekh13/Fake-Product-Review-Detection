"""
utils.py
--------
Utility / helper functions:
  - Rule-based fake review labeling
  - Predict a new review using a trained model
  - Confusion matrix visualization

These can be imported in other scripts or run standalone.
"""

import re
import pickle
import numpy as np


# ── Rule-Based Labeling Helper ────────────────────────────────────────────────

def rule_based_label(review_text, rating=None):
    """
    Apply simple heuristic rules to guess if a review is fake.
    Returns 1 (likely fake) or 0 (likely genuine).

    Rules:
      1. Very short review (< 15 characters) → likely fake
      2. Too many exclamation marks (>= 3)   → likely fake
      3. Repetitive words (any word appears  → likely fake
         more than 4 times)
      4. All-caps words dominate (>50%)      → likely fake
      5. Rating is extreme (1 or 5) with
         very short text                     → likely fake

    NOTE: These are rough heuristics, NOT ground truth.
          Manual labeling or a labeled dataset is more accurate.
    """
    text = str(review_text).strip()

    # Rule 1: Very short reviews
    if len(text) < 15:
        return 1

    # Rule 2: Too many exclamation marks
    exclamation_count = text.count("!")
    if exclamation_count >= 3:
        return 1

    # Rule 3: Repetitive words
    words = re.findall(r"\b\w+\b", text.lower())
    if words:
        from collections import Counter
        word_counts = Counter(words)
        most_common_count = word_counts.most_common(1)[0][1]
        if most_common_count > 4:
            return 1

    # Rule 4: Too many ALL-CAPS words
    all_words = text.split()
    if len(all_words) > 0:
        caps_ratio = sum(1 for w in all_words if w.isupper()) / len(all_words)
        if caps_ratio > 0.5:
            return 1

    # Rule 5: Extreme rating + very short text
    if rating in [1, 5] and len(text) < 40:
        return 1

    return 0


def apply_rule_based_labels(df):
    """
    Apply rule_based_label() to every row in a DataFrame.
    Fills the 'Label' column using the heuristics.
    Useful when you don't have manually labeled data.

    Usage:
        from utils import apply_rule_based_labels
        df = apply_rule_based_labels(df)
    """
    print("[+] Applying rule-based labels ...")
    df["Label"] = df.apply(
        lambda row: rule_based_label(row["Review_Text"], row.get("Rating")),
        axis=1
    )
    fake_count    = (df["Label"] == 1).sum()
    genuine_count = (df["Label"] == 0).sum()
    print(f"    Labeled: {genuine_count} genuine (0), {fake_count} fake (1)")
    return df


# ── Confusion Matrix Visualization ───────────────────────────────────────────

def plot_confusion_matrix(y_true, y_pred, model_name="Model", save_path=None, show=False):
    """
    Plot and optionally save a confusion matrix.

    Args:
        y_true     : True labels
        y_pred     : Predicted labels
        model_name : Title string for the plot
        save_path  : If provided, saves the figure to this path (e.g. 'cm.png')
    """
    import matplotlib.pyplot as plt  # imported here so the web app does not load matplotlib
    from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Genuine (0)", "Fake (1)"]
    )

    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"Confusion Matrix — {model_name}", fontsize=13, pad=12)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"[✓] Confusion matrix saved to '{save_path}'")

    if show:
        plt.show()
    else:
        plt.close(fig)


# ── Predict a New Review ──────────────────────────────────────────────────────

def load_model_and_vectorizer(model_path="model_lr.pkl", vectorizer_path="tfidf_vectorizer.pkl"):
    """
    Load a saved sklearn model and TF-IDF vectorizer from disk.
    Returns (model, vectorizer).
    """
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    with open(vectorizer_path, "rb") as f:
        vectorizer = pickle.load(f)
    return model, vectorizer


def predict_review(review_text, model_path="model_lr.pkl",
                   vectorizer_path="tfidf_vectorizer.pkl"):
    """
    Predict whether a single new review is Genuine or Fake.

    Args:
        review_text    : Raw review string typed by user
        model_path     : Path to saved model .pkl file
        vectorizer_path: Path to saved TF-IDF vectorizer .pkl file

    Returns:
        dict with keys: prediction (0 or 1), label (str), confidence (float)
    """
    import re, string
    import nltk
    nltk.download("stopwords", quiet=True)
    from nltk.corpus   import stopwords

    stop_words = set(stopwords.words("english"))

    # Preprocess (same pipeline as training)
    text = review_text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    tokens = text.split()
    tokens = [t for t in tokens if t not in stop_words and len(t) > 1]
    cleaned = " ".join(tokens)

    # Load model + vectorizer
    model, vectorizer = load_model_and_vectorizer(model_path, vectorizer_path)

    # Transform and predict
    X = vectorizer.transform([cleaned])
    prediction = model.predict(X)[0]
    confidence = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)[0]
        confidence = round(float(np.max(proba)) * 100, 2)

    label = "FAKE" if prediction == 1 else "GENUINE"
    print(f"\n Review : {review_text[:80]}...")
    print(f" Result : {label}")
    if confidence is not None:
        print(f" Confidence: {confidence}%")
    print(f" Rule-based check: {'Likely Fake' if rule_based_label(review_text) == 1 else 'Likely Genuine'}")

    return {"prediction": int(prediction), "label": label, "confidence": confidence}


def predict_from_input():
    """
    Beginner-friendly terminal tester for new reviews.
    """
    print("Type a review and press Enter. Type 'exit' to stop.")
    while True:
        user_text = input("\nEnter review: ").strip()
        if user_text.lower() == "exit":
            print("Exiting prediction tester.")
            break
        if not user_text:
            print("Please enter non-empty text.")
            continue
        predict_review(user_text)


# ── Standalone Demo ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Demo rule-based labeling on a few examples
    samples = [
        ("Great product!!! AMAZING!!!!", 5),
        ("This headphone is excellent. The sound quality is very clear and "
         "the bass is deep. Build quality feels premium. Good value.", 4),
        ("Bad.", 1),
        ("good good good good good good good", 5),
    ]

    print("=== Rule-Based Label Demo ===\n")
    for text, rating in samples:
        label = rule_based_label(text, rating)
        print(f"  Text   : {text[:60]}")
        print(f"  Rating : {rating}  →  Label: {'FAKE' if label == 1 else 'GENUINE'}\n")
