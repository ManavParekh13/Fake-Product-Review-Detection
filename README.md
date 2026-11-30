# 🎧 Fake Product Review Detector
### Agentic AI-Based Detection of Fake Amazon Reviews Using Web Scraping & Machine Learning

---

## 📌 Project Overview

This mini-project detects **fake product reviews** on Amazon (Headphones category) using:
- **Web Scraping** — Collects reviews from Amazon product pages
- **NLP Preprocessing** — Cleans and tokenizes review text
- **TF-IDF + ML Models** — Logistic Regression & Naive Bayes classifiers
- **Rule-Based Heuristics** — Simple helper to auto-label suspicious reviews

> **Scope:** Amazon India · Headphones · 500–1500 reviews max · Beginner-friendly

---

## 🧾 Current Model Note (April 2026)

Your project currently works as a **binary text classifier** for review authenticity:

- **Input supported**:
  - Single review text (CLI)
  - CSV batch input with a configurable review-text column
- **Output provided**:
  - `Pred_Label` (0 = genuine, 1 = fake)
  - `Pred_Class` (GENUINE / FAKE)
  - `Pred_Confidence` (when probability is available)

### What the model can do well right now

- Detect obvious spam-like wording patterns, especially repeated hype phrases and promotional style text.
- Score many reviews in one run for quick triage (`inference.py --input-csv ...`).
- Reuse saved artifacts (`model_lr.pkl`, `model_nb.pkl`, `tfidf_vectorizer.pkl`) without retraining.
- Let you switch between two baseline models:
  - Logistic Regression (`--model lr`)
  - Naive Bayes (`--model nb`)

### Current technical behavior

- Text is normalized to lowercase, punctuation/digits removed, stopwords filtered.
- Features use TF-IDF with unigrams + bigrams (up to 5000 features).
- If labels are missing, rule-based heuristics auto-fill labels so training can proceed.
- Inference is deterministic for a fixed saved model/vectorizer pair.

### Current limitations (important)

- This is a **baseline ML system**, not a production anti-fraud engine.
- Performance depends heavily on label quality; auto-rule labels can introduce bias.
- Primarily text-driven: review metadata is not deeply modeled.
- Domain fit is strongest for your current Amazon headphone-style dataset.
- Model confidence is useful for ranking, but not a guarantee of truth.

### Practical status summary

As of now, your pipeline is in a solid **prototype/academic stage**:

- End-to-end flow is complete (preprocess -> train -> save -> infer).
- Batch scoring is operational and easy to reuse.
- The system is suitable for demonstrations, coursework, and first-pass moderation support.
- For real deployment, you would still need stronger labeling, larger diverse data, and stricter evaluation.

---

## 📊 Evaluation (read this before quoting any accuracy number)

Run `python evaluate.py` to regenerate [RESULTS.md](RESULTS.md). It uses stratified 5-fold cross-validation, fits TF-IDF inside each fold, removes duplicate reviews, and includes a majority-class baseline and a rules-only baseline for context.

**Known limitation:** the training labels in `reviews_labeled_strong_fake.csv` are produced by the hand-written rules in `utils.rule_based_label`, so the rules alone reproduce them exactly. The models therefore learn to imitate those rules, and a high score says nothing about catching real fake reviews. `evaluate.py` prints this warning automatically whenever the rules-only baseline matches the labels.

**Roadmap:** train and evaluate on human-labelled data (for example a public deceptive-review dataset), keep a test set collected separately from training, then compare against the rule baseline.

---

## 📁 Folder Structure

```
├── scraper.py            Scrapes Amazon reviews to reviews_scraped.csv (may be blocked by Amazon)
├── scan_product.py       Scans a product page end to end
├── preprocess.py         Cleans text, removes stopwords, adds rule-based labels
├── train_model.py        Trains Logistic Regression + Naive Bayes, saves .pkl files
├── evaluate.py           Cross-validated evaluation, writes RESULTS.md
├── inference.py          Scores one review or a CSV with the saved models
├── app.py                Flask API + browser UI (http://127.0.0.1:5000)
├── utils.py              Rule-based labeler, confusion-matrix plot, helpers
│
├── reviews_labeled_strong_fake.csv   Training data used by train_model.py
├── reviews.csv           Tiny fallback sample (4 rows)
├── model_lr.pkl, model_nb.pkl, tfidf_vectorizer.pkl   Saved model artifacts
└── requirements.txt
```

---

## ⚙️ Setup Instructions

### 1. Clone / Download the project
```bash
cd project/
```

### 2. Create a virtual environment (recommended)
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac / Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Download NLTK data (automatic on first run, or manual)
```python
python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt')"
```

---

## 🚀 How to Run

### Step 1 — (Optional) Scrape Amazon Reviews

> ⚠️ Amazon actively blocks scrapers. If scraping fails, skip to Step 2 and use the included `reviews.csv`.

Edit `scraper.py` and add your Amazon product review URLs:
```python
PRODUCT_URLS = [
    "https://www.amazon.in/product-reviews/YOUR_ASIN_HERE/",
]
```

Then run:
```bash
python scraper.py
```

**Output:** `reviews_scraped.csv`

After scraping, manually add a `Label` column (0 = genuine, 1 = fake), or use the auto-labeler in `utils.py`:
```python
from utils import apply_rule_based_labels
import pandas as pd
df = pd.read_csv("reviews_scraped.csv")
df = apply_rule_based_labels(df)
df.to_csv("reviews.csv", index=False)
```

---

### Step 2 — Preprocess Data (optional standalone run)
```bash
python preprocess.py
```
**Output:** `reviews_cleaned.csv`

---

### Step 3 — Train the ML Models
```bash
python train_model.py
```

**Output:**
- Printed metrics (Accuracy, Precision, Recall, F1)
- `cm_logistic_regression.png` — Confusion matrix
- `cm_naive_bayes.png` — Confusion matrix
- `model_lr.pkl` — Saved Logistic Regression model
- `model_nb.pkl` — Saved Naive Bayes model
- `tfidf_vectorizer.pkl` — Saved TF-IDF vectorizer

---

### Step 4 — Predict a New Review
```python
from utils import predict_review

predict_review("The sound quality is amazing and bass is perfect for the price!")
predict_review("BEST HEADPHONES EVER!!! BUY NOW!!! AMAZING AMAZING!!!")
```

### Step 5 — Reuse the Saved Model in Future (CLI Inference)

After you train once, use `inference.py` anytime for new predictions.

Single review prediction:
```bash
python inference.py --text "Sound is clear and battery life is decent"
```

Batch prediction for a CSV file:
```bash
python inference.py --input-csv new_reviews.csv --text-column Review_Text
```

Choose model (`lr` or `nb`) and custom output file:
```bash
python inference.py --input-csv new_reviews.csv --model nb --output-csv scored_reviews.csv
```

Batch output adds these columns:
- `Pred_Label` (0 = genuine, 1 = fake)
- `Pred_Class` (GENUINE or FAKE)
- `Pred_Confidence` (if model supports probabilities)

### Step 6 — Run Browser App (Text + Any E-Commerce URL)

Start the local web server:
```bash
python app.py
```

Then open:
```text
http://127.0.0.1:5000
```

What this UI supports:
- Direct review text analysis using saved LR + NB models
- Product URL analysis for any e-commerce page with visible review text
- Automatic extraction of review-like text from the product page HTML

---

## 📊 Example Output

```
==================================================
  Model : Logistic Regression
==================================================
  Accuracy  : 0.8833
  Precision : 0.9000
  Recall    : 0.8571
  F1-Score  : 0.8780

  Full Classification Report:
               precision    recall  f1-score   support

  Genuine (0)       0.87      0.93      0.90         7
     Fake (1)       0.90      0.82      0.86         5

     accuracy                           0.88        12

==================================================
  Model : Naive Bayes
==================================================
  Accuracy  : 0.8333
  Precision : 0.8333
  Recall    : 0.8333
  F1-Score  : 0.8333
```

---

## 🔍 How Fake Review Detection Works

| Signal | Rule |
|--------|------|
| Very short text (< 15 chars) | → Likely Fake |
| 3+ exclamation marks | → Likely Fake |
| Any word repeated 5+ times | → Likely Fake |
| >50% words in ALL CAPS | → Likely Fake |
| Rating 1 or 5 + text < 40 chars | → Likely Fake |

The ML model learns patterns beyond these simple rules from labeled training data.

---

## 📝 Dataset Format

| Column | Description | Example |
|--------|-------------|---------|
| `Review_Text` | Raw review text | "Great sound quality..." |
| `Rating` | Star rating (1–5) | 4 |
| `Verified` | Verified Purchase (Yes/No) | Yes |
| `Date` | Review date | Reviewed in India on 15 March 2024 |
| `Label` | 0 = Genuine, 1 = Fake | 0 |

---

## 💡 Tips

- **More data = better model.** The sample has 60 reviews. Try to get 500+ for meaningful results.
- **Labeling is the hardest part.** Use `rule_based_label()` as a starting point, then manually verify.
- **Amazon blocks scrapers.** Use `time.sleep()` delays, rotate User-Agent strings, and avoid scraping too fast.
- **TF-IDF + Logistic Regression** is a strong baseline for text classification.

---

## 🛠 Tech Stack

| Tool | Purpose |
|------|---------|
| `requests` + `BeautifulSoup` | Web scraping |
| `pandas` | Data handling |
| `nltk` | Stopword removal, tokenization |
| `scikit-learn` | TF-IDF, ML models, metrics |
| `matplotlib` | Confusion matrix plots |

---

*Built as a mini academic project — not for production use.*
#   F a k e - P r o d u c t - R e v i e w - D e t e c t i o n 
 
 