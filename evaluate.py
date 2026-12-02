"""
evaluate.py
-----------
Evaluates the models and writes RESULTS.md. Two parts:

Part 1. Real, source-labelled data (review_datasets.py)
  * Salminen et al. fake reviews dataset (computer-generated vs original Amazon reviews).
    Duplicates removed, then one stratified 80/20 split. The 20% test set is touched once,
    at the end, by every model. No hyperparameter tuning was done.
  * Baselines: majority class, the hand-written rules, and a review-length-only model.
  * Cross-dataset: Ott et al. deceptive hotel reviews (written-to-order vs truthful), in both
    directions, plus Ott in-domain 5-fold CV on the corpus's own folds for reference.

Part 2. The original rule-labelled data (reviews_labeled_strong_fake.csv)
  * Kept to document the label-leakage problem: the rules reproduce the labels exactly.

Usage:
    python evaluate.py               # evaluate and write RESULTS.md
    python evaluate.py --save-model  # also save models/review_classifier.joblib + model_card.json
"""

import argparse
import datetime as dt
import os

import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (PredefinedSplit, StratifiedKFold,
                                     cross_val_predict, train_test_split)
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer

from real_model import RANDOM_STATE, build_pipeline, save_model
from review_datasets import SALMINEN_SHA256, load_ott, load_salminen
from utils import rule_based_label

TEST_SIZE = 0.20
LEGACY_FILE = "reviews_labeled_strong_fake.csv"
LEGACY_TFIDF_MAX_FEATS = 5000
N_SPLITS = 5


def metrics(y_true, y_pred, y_score=None):
    out = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
    }
    out["ROC AUC"] = roc_auc_score(y_true, y_score) if y_score is not None else float("nan")
    return out


def fmt(v):
    return "–" if v != v else f"{v:.3f}"


def table(rows):
    cols = ["Accuracy", "Precision", "Recall", "F1", "ROC AUC"]
    lines = ["| Model | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for name, m in rows.items():
        lines.append(f"| {name} | " + " | ".join(fmt(m[c]) for c in cols) + " |")
    return lines


def cm_lines(y_true, y_pred, neg="genuine", pos="fake"):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return [
        f"| | Predicted {neg} | Predicted {pos} |", "|---|---|---|",
        f"| Actual {neg} | {tn} | {fp} |", f"| Actual {pos} | {fn} | {tp} |",
    ]


def _log_lengths(texts):
    return np.log1p(np.array([len(t) for t in texts], dtype=float)).reshape(-1, 1)


def length_only_model():
    """Logistic regression on log(character count) alone: is the task just 'CG reviews are shorter'?"""
    return make_pipeline(FunctionTransformer(_log_lengths), LogisticRegression())


# ── Part 1: real data ─────────────────────────────────────────────────────────

def evaluate_real(save=False):
    df = load_salminen()
    n_raw = len(df)
    # Drop texts that occur more than once (including any that appear with both labels).
    df = df[~df["text"].duplicated(keep=False)].reset_index(drop=True)
    n_dedup = len(df)

    train, test = train_test_split(df, test_size=TEST_SIZE, stratify=df["label"], random_state=RANDOM_STATE)
    y_tr, y_te = train["label"].values, test["label"].values
    print(f"[+] Salminen: {n_raw} rows, {n_dedup} after removing duplicated texts; "
          f"train {len(train)}, test {len(test)}")

    rows, preds = {}, {}

    majority = DummyClassifier(strategy="most_frequent").fit(train["text"], y_tr)
    rows["Majority class (baseline)"] = metrics(y_te, majority.predict(test["text"]))

    rule_pred = np.array([rule_based_label(t, r) for t, r in zip(test["text"], test["rating"])])
    rows["Hand-written rules (`utils.rule_based_label`)"] = metrics(y_te, rule_pred)

    length = length_only_model().fit(train["text"], y_tr)
    rows["Review length only (logistic regression)"] = metrics(
        y_te, length.predict(test["text"]), length.predict_proba(test["text"])[:, 1])

    models = {}
    for kind, name in [("nb", "TF-IDF + Naive Bayes"), ("lr", "TF-IDF + Logistic Regression")]:
        print(f"[+] Training {name} ...")
        model = build_pipeline(kind).fit(train["text"], y_tr)
        p = model.predict(test["text"])
        rows[name] = metrics(y_te, p, model.predict_proba(test["text"])[:, 1])
        preds[name] = p
        models[kind] = model

    lr = models["lr"]
    test = test.assign(pred=preds["TF-IDF + Logistic Regression"])
    by_cat = (test.assign(correct=lambda d: d["pred"] == d["label"])
              .groupby("category")["correct"].agg(["mean", "size"]).sort_values("mean"))

    # Which terms the model relies on most (global view).
    names = lr.named_steps["tfidf"].get_feature_names_out()
    coef = lr.named_steps["clf"].coef_[0]
    top_fake = [names[i] for i in np.argsort(-coef)[:15]]
    top_real = [names[i] for i in np.argsort(coef)[:15]]

    # ── Cross-dataset ──
    cross = {}
    try:
        ott = load_ott()
        y_ott = ott["label"].values
        cross["A"] = metrics(y_ott, lr.predict(ott["text"]), lr.predict_proba(ott["text"])[:, 1])

        ott_model = build_pipeline("lr").fit(ott["text"], y_ott)
        cross["B"] = metrics(y_te, ott_model.predict(test["text"]), ott_model.predict_proba(test["text"])[:, 1])

        fold_ids = ott["fold"].str.replace("fold", "").astype(int).values - 1
        cv_pred = cross_val_predict(build_pipeline("lr"), ott["text"], y_ott, cv=PredefinedSplit(fold_ids),
                                    method="predict_proba")[:, 1]
        cross["C"] = metrics(y_ott, (cv_pred >= 0.5).astype(int), cv_pred)
        cross_error = None
    except Exception as exc:  # network or checksum problems should not hide Part 1
        cross_error = f"{type(exc).__name__}: {exc}"
        print(f"[!] Cross-dataset check skipped: {cross_error}")

    lr_m = rows["TF-IDF + Logistic Regression"]
    lines = [
        "# Evaluation results",
        "",
        f"Generated by `python evaluate.py` on {dt.date.today().isoformat()} "
        f"(scikit-learn {sklearn.__version__}). Re-run it after changing the data or the model.",
        "",
        "## Part 1. Public, source-labelled data",
        "",
        "### What the label means",
        "",
        "Dataset: **Salminen et al. (2022), \"Fake Reviews Dataset\"** ([OSF](https://osf.io/tyue9/), CC BY 4.0). "
        "Amazon product reviews from 10 categories. Half are **original reviews written by people (OR)**; "
        "half are **computer-generated (CG)** by a GPT-2 model fine-tuned on Amazon reviews. "
        "So \"fake\" here means *machine-generated text*. It does **not** mean a human writing a dishonest "
        "review, a paid review, or a review of a product the writer never bought.",
        "",
        "### Setup",
        "",
        f"- {n_raw} rows; {n_raw - n_dedup} rows whose text appears more than once were removed, leaving {n_dedup}.",
        f"- One stratified split, seed {RANDOM_STATE}: {len(train)} train / {len(test)} held-out test "
        f"({int(y_te.sum())} CG, {int((y_te == 0).sum())} original). Nothing was tuned against the test set.",
        "- TF-IDF (unigrams + bigrams, min_df 2, up to 50,000 features, sublinear tf) is fitted on the training "
        "split only, inside a scikit-learn Pipeline. Same text cleaning as the rest of the project (`preprocess.py`).",
        "- No hyperparameter tuning: library defaults (Logistic Regression C = 1.0, Naive Bayes alpha = 1.0).",
        "- \"Positive\" class for precision / recall / F1 = computer-generated (fake).",
        "",
        "### Scores on the held-out test set",
        "",
        *table(rows),
        "",
        "### Confusion matrix, TF-IDF + Logistic Regression (held-out test set)",
        "",
        *cm_lines(y_te, preds["TF-IDF + Logistic Regression"], neg="original", pos="computer-generated"),
        "",
        "### Accuracy by product category (Logistic Regression, test set)",
        "",
        "| Category | Accuracy | Test reviews |", "|---|---|---|",
        *[f"| {c.replace('_', ' ')} | {r['mean']:.3f} | {int(r['size'])} |" for c, r in by_cat.iterrows()],
        "",
        "### Terms the model leans on most",
        "",
        f"- Towards computer-generated: {', '.join(f'`{t}`' for t in top_fake)}",
        f"- Towards original: {', '.join(f'`{t}`' for t in top_real)}",
        "",
        "### Cross-dataset check",
        "",
    ]
    if cross_error:
        lines += [f"Skipped: could not load the Ott corpus ({cross_error}).", ""]
    else:
        lines += [
            "Second dataset: **Ott et al. (2011, 2013), Deceptive Opinion Spam Corpus v1.4** "
            "([myleott.com](https://myleott.com/op_spam_v1.4.zip), CC BY-NC-SA 3.0; downloaded at run time, "
            "not stored in this repo). 1,600 Chicago hotel reviews: 800 **deceptive** (written to order by "
            "Mechanical Turk workers who had not stayed at the hotel) and 800 **truthful** (from review sites). "
            "This is a different task: humans writing dishonest reviews, not machine-generated text.",
            "",
            *table({
                "A. Trained on Salminen (train split) → tested on all 1,600 Ott reviews": cross["A"],
                "B. Trained on all of Ott → tested on the Salminen test set": cross["B"],
                "C. Ott in-domain, 5-fold CV on the corpus's own folds (reference)": cross["C"],
            }),
            "",
            "Rows A and B show whether what one model learned transfers to the other kind of fake review. "
            "Row C shows that the same pipeline can learn the Ott task when trained on it.",
            "",
        ]

    a_acc = cross.get("A", {}).get("Accuracy", float("nan"))
    lines += [
        "### What this model is good at, and its limits",
        "",
        f"- On held-out reviews from the same dataset it separates GPT-2-generated reviews from original ones "
        f"with {lr_m['Accuracy']:.1%} accuracy (F1 {lr_m['F1']:.3f}), against 50% for the majority baseline "
        f"and {rows['Hand-written rules (`utils.rule_based_label`)']['Accuracy']:.1%} for the hand-written rules.",
        "- It is a detector of one kind of machine-generated text: reviews produced by a 2021-era GPT-2 model "
        "fine-tuned on Amazon reviews. Text from newer models (GPT-4-class, Claude, Llama) was not in the data "
        "and was not tested; expect it to do much worse on such text.",
        (f"- It does not detect human-written deceptive reviews: on the Ott hotel corpus it scores "
         f"{a_acc:.1%} accuracy, against 50% for chance." if a_acc == a_acc else
         "- It was not checked on human-written deceptive reviews in this run (cross-dataset check skipped)."),
        "- It reads only the text. It knows nothing about the reviewer, purchase history, timing or ratings "
        "patterns, which real fraud detection relies on.",
        f"- Length alone is a weak signal here ({rows['Review length only (logistic regression)']['Accuracy']:.1%}), "
        "so the model relies on word choice and phrasing. A generator that avoids those habits, or a "
        "human who edits generated text, would get past it more often.",
        "- A \"fake\" verdict is a probability from a statistical model, not proof. Do not use it to accuse "
        "anyone.",
        "",
    ]

    if save:
        card = {
            "model": "TF-IDF (1-2 grams) + LogisticRegression",
            "trained_on": "Salminen et al. 2022 Fake Reviews Dataset (train split)",
            "label_meaning": "1 = computer-generated (GPT-2) review, 0 = original human review",
            "dataset_sha256": SALMINEN_SHA256,
            "train_rows": int(len(train)),
            "test_rows": int(len(test)),
            "test_metrics": {k: round(float(v), 4) for k, v in lr_m.items()},
            "cross_dataset_ott_accuracy": None if a_acc != a_acc else round(float(a_acc), 4),
            "sklearn_version": sklearn.__version__,
            "trained_at": dt.date.today().isoformat(),
            "random_state": RANDOM_STATE,
        }
        save_model(lr, card)
        print("[✓] Saved models/review_classifier.joblib and models/model_card.json")

    return lines


# ── Part 2: legacy rule-labelled data ─────────────────────────────────────────

def evaluate_legacy():
    from preprocess import add_rule_labels, load_and_clean, preprocess_dataframe

    df = load_and_clean(LEGACY_FILE, require_label=False)
    df = add_rule_labels(df)
    df = preprocess_dataframe(df)
    df = df.drop_duplicates(subset="Review_Text").reset_index(drop=True)
    texts, y = df["Cleaned_Text"], df["Label"].astype(int).values
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    def tfidf():
        return TfidfVectorizer(max_features=LEGACY_TFIDF_MAX_FEATS, ngram_range=(1, 2))

    models = {
        "Majority class (baseline)": make_pipeline(tfidf(), DummyClassifier(strategy="most_frequent")),
        "Logistic Regression": make_pipeline(
            tfidf(), LogisticRegression(max_iter=1000, random_state=RANDOM_STATE, class_weight="balanced")),
        "Naive Bayes": make_pipeline(tfidf(), MultinomialNB()),
    }
    rows = {}
    for name, model in models.items():
        fold_rows = []
        for tr, te in skf.split(texts, y):
            model.fit(texts.iloc[tr], y[tr])
            fold_rows.append(metrics(y[te], model.predict(texts.iloc[te])))
        rows[name] = pd.DataFrame(fold_rows)
    rule_pred = df.apply(lambda r: rule_based_label(r["Review_Text"], r.get("Rating")), axis=1).values
    rule_m = metrics(y, rule_pred)

    cols = ["Accuracy", "Precision", "Recall", "F1"]
    lines = [
        "## Part 2. The original rule-labelled data (kept to document a mistake)",
        "",
        f"`{LEGACY_FILE}`: {len(df)} unique reviews, {int((y == 0).sum())} genuine / {int((y == 1).sum())} fake. "
        f"Stratified {N_SPLITS}-fold CV, TF-IDF fitted inside each fold. Mean ± standard deviation across folds.",
        "",
        "| Model | " + " | ".join(cols) + " |", "|---" * 5 + "|",
    ]
    for name, s in rows.items():
        lines.append(f"| {name} | " + " | ".join(f"{s[c].mean():.3f} ± {s[c].std():.3f}" for c in cols) + " |")
    lines.append("| Hand-written rules only | " + " | ".join(f"{rule_m[c]:.3f}" for c in cols) + " |")
    lines.append("")
    if rule_m["Accuracy"] >= 0.99:
        lines += [
            "> **Warning: the labels in this dataset are reproduced exactly by the hand-written rules.** "
            f"The rules-only row scores {rule_m['Accuracy']:.3f} accuracy, which means the labels were produced "
            "by those rules. The models learn to imitate the rules, and their perfect scores are label leakage, "
            "not skill. This is why Part 1 exists.",
            "",
        ]
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--save-model", action="store_true", help="save the Logistic Regression pipeline")
    args = parser.parse_args()

    lines = evaluate_real(save=args.save_model)
    if os.path.exists(LEGACY_FILE):
        lines += evaluate_legacy()

    with open("RESULTS.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
