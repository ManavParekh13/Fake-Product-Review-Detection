# Fake Product Review Detection

A student project that classifies product reviews as "genuine" or "fake" using TF-IDF features with Logistic Regression and Naive Bayes, plus a Flask web page for trying it out.

**Read the evaluation section before quoting any number from this project.** The current models were trained on labels that hand-written rules produced, so their perfect scores show label leakage, not skill.

---

## Status

| Feature | Status | Notes |
|---|---|---|
| Text preprocessing (lowercase, strip punctuation/digits, NLTK stopwords) | ✅ real | `preprocess.py` |
| Rule-based labeller (`utils.rule_based_label`) | ✅ real | Five hand-written heuristics. Not ground truth. |
| TF-IDF + Logistic Regression / Naive Bayes training | ✅ real | `train_model.py` |
| Training labels | 🟡 partial | Produced by the rules above, so the models only learn to copy the rules. |
| Honest evaluation (dedup, 5-fold CV, baselines) | ✅ real | `evaluate.py` writes [RESULTS.md](RESULTS.md) |
| Detecting real fake reviews | ❌ not built | No human- or source-labelled data yet. |
| CLI inference (`inference.py`) | ✅ real | Single text or CSV. |
| Flask web page (`app.py`) | ✅ real | Local only. Loads only the repo's own pickles. |
| Amazon scraper (`scraper.py`, `scan_product.py`) | 🟡 partial | Local tool; Amazon often blocks it. |
| Training data | 🧪 simulated | `reviews_labeled_strong_fake.csv` reads as template-generated (the same sentence frames repeat dozens of times); there is no record that it was scraped from live pages. |
| Tests (`pytest`) | ✅ real | 32 tests: preprocessing, rules, inference, Flask endpoints. Run in CI before `evaluate.py`. |
| Input validation in `app.py` | ✅ real | Type, length (5,000 chars), rating 1–5, verified Yes/No, 64 KB body limit. |
| Deployment | ❌ not built | |

---

## Evaluation results

Run on 3 Dec 2026 with `python evaluate.py` (full output in [RESULTS.md](RESULTS.md)). 258 unique reviews, stratified 5-fold cross-validation, TF-IDF fitted inside each fold.

| Model | Accuracy | F1 (fake class) |
|---|---|---|
| Always predict "genuine" (majority baseline) | 0.601 | 0.000 |
| Logistic Regression | 1.000 | 1.000 |
| Naive Bayes | 1.000 | 1.000 |
| The hand-written rules alone | 1.000 | 1.000 |

**What this means in plain words.** The rules alone reproduce every label perfectly. That means the labels *are* the rules' output. The models scored 1.000 because they learned to copy five simple rules (short text, many exclamation marks, a repeated word, mostly capital letters, extreme rating with short text). That is label leakage. It tells us nothing about whether the models can catch a real fake review written by a person or a bot that avoids those patterns.

The dataset is also small (258 unique reviews) and reads as template-generated, so even a non-leaky score on it would not generalise.

**What would make a real claim:**

1. Labels that come from somewhere other than the rules: a public dataset labelled by its source (for example reviews known to be computer-generated, or reviews written to order as deceptive), or reviews labelled by people.
2. A test set held out before any training or tuning.
3. Comparison against the majority baseline and against the rules, so it is clear the model adds something.
4. A check on a second, different dataset, to see whether it transfers.

---

## Folder structure

```
├── scraper.py            Scrapes Amazon reviews to reviews_scraped.csv (often blocked by Amazon)
├── scan_product.py       Scrapes and scores a product page from the command line
├── preprocess.py         Cleans text, removes stopwords, adds rule-based labels
├── train_model.py        Trains Logistic Regression + Naive Bayes, saves .pkl files
├── evaluate.py           Cross-validated evaluation, writes RESULTS.md
├── inference.py          Scores one review or a CSV with the saved models
├── app.py                Flask API + browser UI (http://127.0.0.1:5000)
├── utils.py              Rule-based labeller, confusion-matrix plot, helpers
├── seed_dataset.py       Generates template-based sample reviews
├── manual_dataset_entry.py  Interactive helper for hand-labelling reviews
│
├── reviews_labeled_strong_fake.csv   Training data used by train_model.py
├── model_lr.pkl, model_nb.pkl, tfidf_vectorizer.pkl   Saved model artifacts
└── requirements.txt
```

---

## Data files

| File | Where it came from | Labels | Keep in repo? |
|---|---|---|---|
| `reviews_scraped.csv` | Saved by `scraper.py`, but the text reads as template-generated (same sentence frames repeat), so it is probably not real scraped data. 300 rows, 239 unique. | None | Yes, small (49 KB) and it is the unlabelled input to the file below. |
| `reviews_labeled_strong_fake.csv` | 155 genuine-looking reviews from `reviews_scraped.csv` plus 103 hype/spam reviews in the style of `seed_dataset.py`. 300 rows, 258 unique. | From the rules | Yes, small (43 KB); it is needed to reproduce the leakage check. |
| `reviews.csv` | The 4-row fallback in `scraper.get_fallback_reviews()`. | None | Yes, tiny sample. |
| `new_reviews.csv` | 4 hand-written sample inputs for `inference.py --input-csv`. | None | Yes, example input. |
| `model_lr.pkl`, `model_nb.pkl`, `tfidf_vectorizer.pkl` | Generated by `train_model.py` (scikit-learn 1.9.1). | – | Yes for now, because `app.py` needs them to start. |
| `reviews_labeled.csv`, `reviews_cleaned.csv`, `cm_*.png` | Generated by `train_model.py` / `preprocess.py`. | – | No, git-ignored. |

---

## Setup

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements-dev.txt   # runtime deps + pytest, all pinned
python -c "import nltk; nltk.download('stopwords')"
python -m pytest                      # run the tests
```

## How to run

```bash
python evaluate.py        # honest evaluation, writes RESULTS.md
python train_model.py     # retrain and save model_lr.pkl, model_nb.pkl, tfidf_vectorizer.pkl
python inference.py --text "Sound is clear and battery life is decent"
python inference.py --input-csv new_reviews.csv --text-column Review_Text
python app.py             # web page at http://127.0.0.1:5000
```

`train_model.py` prints a train/test score too. Ignore it: it has the same leakage problem, and its single split is less reliable than the cross-validation in `evaluate.py`.

### Scraping (local only)

`scraper.py` and `scan_product.py` fetch Amazon pages. Amazon actively blocks scrapers and its terms restrict automated access, so treat these as local experiments only. If scraping fails, use the included CSV files.

---

## The hand-written rules

| Signal | Rule |
|--------|------|
| Very short text (< 15 chars) | → fake |
| 3+ exclamation marks | → fake |
| Any word repeated 5+ times | → fake |
| > 50% of words in ALL CAPS | → fake |
| Rating 1 or 5 and text < 40 chars | → fake |

These catch only crude spam. A fake review that is long, calm and specific passes all five.

---

## Dataset format

| Column | Description | Example |
|--------|-------------|---------|
| `Review_Text` | Raw review text | "Great sound quality..." |
| `Rating` | Star rating (1–5) | 4 |
| `Verified` | Verified purchase (Yes/No) | Yes |
| `Date` | Review date | Reviewed in India on 15 March 2024 |
| `Label` | 0 = genuine, 1 = fake | 0 |

---

## Tech stack

Python, pandas, scikit-learn, NLTK, Flask, requests + BeautifulSoup (scraper), matplotlib (confusion-matrix plots).

*Academic project, not for production use.*
