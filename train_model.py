"""
train_model.py
--------------
Full ML pipeline:
  1. Load & clean data          (preprocess.py)
  2. TF-IDF feature extraction
  3. Train Logistic Regression + Naive Bayes
  4. Evaluate: Accuracy, Precision, Recall, F1
  5. Plot confusion matrices    (utils.py)
  6. Save models for later use

Usage:
    python train_model.py
"""

import pickle
import os
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model            import LogisticRegression
from sklearn.naive_bayes             import MultinomialNB
from sklearn.model_selection         import train_test_split
from sklearn.metrics                 import (accuracy_score, precision_score,
                                             recall_score, f1_score,
                                             classification_report)

# Our own modules
from preprocess import load_and_clean, preprocess_dataframe, add_rule_labels
from utils      import plot_confusion_matrix


# ── Configuration ─────────────────────────────────────────────────────────────

DATA_FILE_CANDIDATES = [
    "reviews_labeled_strong_fake.csv",
    "reviews_labeled.csv",
    "reviews_manual.csv",
    "reviews_cleaned.csv",
    "reviews.csv",
    "reviews_scraped.csv",
]
TEST_SIZE        = 0.20                   # 80/20 train-test split
RANDOM_STATE     = 42                     # For reproducibility
TFIDF_MAX_FEATS  = 5000                   # Max features for TF-IDF
SAVE_MODELS      = True                   # Save trained models to disk


# ── Step 1 : Load & Clean ─────────────────────────────────────────────────────

def load_data():
    data_file = None
    for candidate in DATA_FILE_CANDIDATES:
        if os.path.exists(candidate):
            data_file = candidate
            break

    if not data_file:
        raise FileNotFoundError("No input dataset found.")

    print(f"[+] Using input file: {data_file}")
    df = load_and_clean(data_file, require_label=False)

    # Ensure we have integer labels for all rows
    df = add_rule_labels(df)
    df.to_csv("reviews_labeled.csv", index=False)
    print("[✓] Labeled data saved to 'reviews_labeled.csv'")

    df = preprocess_dataframe(df)
    return df


# ── Step 2 : TF-IDF Feature Extraction ───────────────────────────────────────

def extract_features(df):
    """
    Convert 'Cleaned_Text' column into TF-IDF feature matrix.
    Returns X (matrix), y (labels), and the fitted vectorizer.
    """
    print(f"\n[+] Extracting TF-IDF features (max {TFIDF_MAX_FEATS} features) ...")
    vectorizer = TfidfVectorizer(max_features=TFIDF_MAX_FEATS, ngram_range=(1, 2))
    X = vectorizer.fit_transform(df["Cleaned_Text"])
    y = df["Label"].values
    print(f"    Feature matrix shape: {X.shape}")
    return X, y, vectorizer


# ── Step 3 : Train & Evaluate ─────────────────────────────────────────────────

def evaluate_model(model, X_test, y_test, model_name):
    """
    Print a full classification report and return metrics as a dict.
    """
    y_pred = model.predict(X_test)

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec  = recall_score(y_test, y_pred, zero_division=0)
    f1   = f1_score(y_test, y_pred, zero_division=0)

    print(f"\n{'='*50}")
    print(f"  Model : {model_name}")
    print(f"{'='*50}")
    print(f"  Accuracy  : {acc:.4f}")
    print(f"  Precision : {prec:.4f}")
    print(f"  Recall    : {rec:.4f}")
    print(f"  F1-Score  : {f1:.4f}")
    print(f"\n  Full Classification Report:")
    print(classification_report(y_test, y_pred,
                                target_names=["Genuine (0)", "Fake (1)"],
                                zero_division=0))
    return y_pred, {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}


def train_logistic_regression(X_train, y_train):
    print("\n[+] Training Logistic Regression ...")
    model = LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_STATE,
        class_weight="balanced",
    )
    model.fit(X_train, y_train)
    return model


def train_naive_bayes(X_train, y_train):
    print("[+] Training Naive Bayes ...")
    model = MultinomialNB()
    model.fit(X_train, y_train)
    return model


# ── Step 4 : Save Models ──────────────────────────────────────────────────────

def save_pickle(obj, path):
    with open(path, "wb") as f:
        pickle.dump(obj, f)
    print(f"[✓] Saved: {path}")


# ── Main Pipeline ─────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  Fake Review Detection — ML Training Pipeline")
    print("=" * 60)

    # 1. Load & preprocess
    df = load_data()
    print(f"\n    Label distribution:\n{df['Label'].value_counts().to_string()}")

    # 2. Feature extraction
    X, y, vectorizer = extract_features(df)

    # 3. Train / test split
    n_samples = len(y)
    n_classes = len(set(y))
    min_class_count = pd.Series(y).value_counts().min()

    test_count = max(int(round(TEST_SIZE * n_samples)), n_classes)
    if test_count >= n_samples:
        test_count = max(1, n_samples - 1)
    test_size = test_count / n_samples

    stratify_target = y if (test_count >= n_classes and min_class_count >= 2) else None
    if stratify_target is None:
        print("[!] Dataset is very small. Using non-stratified split.")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=RANDOM_STATE,
        stratify=stratify_target,
    )
    print(f"\n[+] Split: {X_train.shape[0]} train, {X_test.shape[0]} test samples")

    # 4a. Logistic Regression
    lr_model   = train_logistic_regression(X_train, y_train)
    lr_preds, lr_metrics = evaluate_model(lr_model, X_test, y_test,
                                          "Logistic Regression")

    # 4b. Naive Bayes
    nb_model   = train_naive_bayes(X_train, y_train)
    nb_preds, nb_metrics = evaluate_model(nb_model, X_test, y_test,
                                          "Naive Bayes")

    # 5. Confusion matrices
    print("\n[+] Plotting confusion matrices ...")
    plot_confusion_matrix(y_test, lr_preds,
                          model_name="Logistic Regression",
                          save_path="cm_logistic_regression.png")
    plot_confusion_matrix(y_test, nb_preds,
                          model_name="Naive Bayes",
                          save_path="cm_naive_bayes.png")

    # 6. Save best model (pick higher F1) + vectorizer
    if SAVE_MODELS:
        print("\n[+] Saving models ...")
        save_pickle(lr_model,   "model_lr.pkl")
        save_pickle(nb_model,   "model_nb.pkl")
        save_pickle(vectorizer, "tfidf_vectorizer.pkl")

    # 7. Summary
    print("\n" + "=" * 60)
    print("  RESULTS SUMMARY")
    print("=" * 60)
    print(f"  {'Metric':<12} {'Log. Regression':>18} {'Naive Bayes':>14}")
    print(f"  {'-'*44}")
    for metric in ["accuracy", "precision", "recall", "f1"]:
        print(f"  {metric.capitalize():<12} "
              f"{lr_metrics[metric]:>18.4f} "
              f"{nb_metrics[metric]:>14.4f}")
    print("=" * 60)

    best = "Logistic Regression" if lr_metrics["f1"] >= nb_metrics["f1"] \
           else "Naive Bayes"
    print(f"\n  Best model by F1: {best}")
    print("\n[✓] Training complete!\n")
    print("  To predict a new review, run:")
    print("    from utils import predict_review")
    print("    predict_review('Your review text here')")


if __name__ == "__main__":
    main()
