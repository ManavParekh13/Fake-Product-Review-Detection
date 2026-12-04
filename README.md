# Fake Product Review Detection

[![CI](https://github.com/ManavParekh13/Fake-Product-Review-Detection/actions/workflows/ci.yml/badge.svg)](https://github.com/ManavParekh13/Fake-Product-Review-Detection/actions/workflows/ci.yml)
[![Uptime](https://github.com/ManavParekh13/Fake-Product-Review-Detection/actions/workflows/uptime.yml/badge.svg)](https://github.com/ManavParekh13/Fake-Product-Review-Detection/actions/workflows/uptime.yml)

**Live demo: <https://fake-review-detector-l5li.onrender.com>** (Render Free, deployed 5 Dec 2026; see [DEPLOYMENT.md](DEPLOYMENT.md)). It runs on a free plan that sleeps after 15 minutes without visitors, so **the first request may take about a minute**.

A student project that detects **machine-generated product reviews** with TF-IDF features and Logistic Regression, trained and tested on a public, source-labelled dataset, plus a Flask web page for trying it out.

**What "fake" means here:** written by a language model (GPT-2) instead of a person. The model has **not** learned to spot humans writing dishonest reviews; a cross-dataset test shows it is at chance on that task. Read [Evaluation](#evaluation-results) before quoting any number.

![Screenshot: a pasted review scored 91% likely machine-generated, with the words that drove the score](docs/screenshot.png)

![Screenshot: Many reviews mode, six pasted reviews with a summary and per-review scores](docs/screenshot-batch.png)

### Results at a glance

| Test | Accuracy | Notes |
|---|---|---|
| Generated vs human Amazon reviews, held-out test set (8,079 reviews) | **0.906** | F1 0.905, ROC AUC 0.968. Baseline 0.500. |
| Same test, the project's original hand-written rules | 0.522 | Barely better than a coin flip. |
| Human-written deceptive hotel reviews (Ott et al., different task) | 0.499 | Chance. The model does not detect human lies. |

---

## Status

| Feature | Status | Notes |
|---|---|---|
| Machine-generated review detector | ✅ real | TF-IDF + Logistic Regression trained on Salminen et al. 2022 (CC BY 4.0). 0.906 accuracy on 8,079 held-out reviews. `models/review_classifier.joblib` |
| Detecting human-written deceptive reviews | ❌ not built | Cross-dataset test on Ott et al. hotel reviews: 0.499 accuracy (chance). |
| Honest evaluation | ✅ real | Held-out test set, baselines, confusion matrix, per-category and cross-dataset checks. `evaluate.py` writes [RESULTS.md](RESULTS.md). |
| Text preprocessing (lowercase, strip punctuation/digits, NLTK stopwords) | ✅ real | `preprocess.py` |
| Rule-based labeller (`utils.rule_based_label`) | ✅ real | Five hand-written heuristics. 0.522 accuracy on the real test set: barely above chance. |
| Original models (`model_lr.pkl`, `model_nb.pkl`) | 🧪 simulated | Trained on rule-generated labels, so they only copy the rules. Kept for the leakage write-up. |
| Original training data | 🧪 simulated | `reviews_labeled_strong_fake.csv` reads as template-generated; labels come from the rules. |
| CLI inference (`inference.py`) | ✅ real | Single text or CSV. Uses the real-data model by default; `--model lr/nb` for the original ones. |
| One-review web demo (`app.py`, `static/index.html`) | ✅ real | Probability of being machine-generated plus the top TF-IDF terms behind it. Loads only the repo's own model file. |
| Many-reviews mode (`/api/predict-batch`) | ✅ real | Paste up to 50 reviews (blank line between them): per-review scores sorted by probability, plus a summary (share flagged, share above 80%, average). Live on the public site. |
| Product-URL analysis (`/api/analyze-url`, `url_scan.py`) | 🟡 partial | **Local only.** Off unless you start the app with `ENABLE_URL_SCAN=1`, and always off on Render / Hugging Face. Blocks private / local addresses (SSRF), re-checks redirects, 3 MB / 15 s limits. Reads only review elements. Amazon answers scripts with a CAPTCHA, which the app reports instead of trying to get past; there, copy the reviews into Many reviews. |
| Amazon scraper (`scraper.py`, `scan_product.py`) | 🟡 partial | Local command-line tool only, never run by the server. Amazon often blocks it. `scan_product.py` still uses the original models. |
| Tests (`pytest`) | ✅ real | 93 tests: preprocessing, rules, datasets, model, inference, Flask endpoints, batch scoring, URL-analysis switch and SSRF blocking. CI also smoke-tests gunicorn and the Docker image. |
| Input validation in `app.py` | ✅ real | JSON object, string, 20–5,000 characters per review, max 50 reviews, 256 KB body limit, security headers (CSP, nosniff). |
| Live deployment | ✅ real | <https://fake-review-detector-l5li.onrender.com> on Render Free. Smoke-tested 5 Dec 2026: `/health`, page, `/api/predict`, input validation, security headers. |
| Daily uptime check (`uptime.yml`) | ✅ real | Checks `/health`, the page and `/api/predict` once a day at 02:23 UTC until 9 Jan 2027, then stops by itself. A failure emails the repo owner. |
| Deployment config | ✅ real | `render.yaml` (Render Free, recommended), `Procfile`, `Dockerfile` (Hugging Face Spaces). Steps in [DEPLOYMENT.md](DEPLOYMENT.md). |

---

## Evaluation results

Full output: [RESULTS.md](RESULTS.md), regenerated by `python evaluate.py`.

### Main result: machine-generated vs original reviews

**Data.** [Salminen et al. (2022) Fake Reviews Dataset](https://osf.io/tyue9/), CC BY 4.0: 40,432 Amazon reviews in 10 categories, half written by people and half generated by a GPT-2 model fine-tuned on Amazon reviews. After removing 40 duplicated texts, one stratified split gives 32,313 training and **8,079 held-out test** reviews. TF-IDF is fitted on the training split only, and nothing was tuned against the test set.

| Model (held-out test set) | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|
| Always predict one class (majority baseline) | 0.500 | – | 0.000 | 0.000 | – |
| The project's hand-written rules | 0.522 | 0.526 | 0.435 | 0.476 | – |
| Review length only | 0.539 | 0.536 | 0.575 | 0.555 | 0.557 |
| TF-IDF + Naive Bayes | 0.898 | 0.903 | 0.891 | 0.897 | 0.966 |
| **TF-IDF + Logistic Regression** (used by the app) | **0.906** | **0.916** | **0.894** | **0.905** | **0.968** |

Confusion matrix (Logistic Regression, test set): of 4,043 original reviews, 331 were wrongly flagged as generated; of 4,036 generated reviews, 427 were missed. Accuracy is between 0.897 and 0.915 in every product category.

### Cross-dataset check: does it catch human-written deceptive reviews?

[Ott et al. Deceptive Opinion Spam Corpus](https://myleott.com/op_spam_v1.4.zip) (CC BY-NC-SA 3.0): 1,600 hotel reviews, half written to order by Mechanical Turk workers who never stayed at the hotel and half real.

| Setup | Accuracy | ROC AUC |
|---|---|---|
| Trained on Salminen → tested on Ott | 0.499 | 0.479 |
| Trained on Ott → tested on Salminen test set | 0.486 | 0.418 |
| Ott only, 5-fold CV on its own folds (reference) | 0.868 | 0.947 |

**No transfer in either direction.** Spotting machine-generated text and spotting a human lying are different tasks, and a model trained on one is at chance on the other. The same pipeline does learn the Ott task (0.868) when trained on it.

### What the model is good at, and its limits

- **Good at:** telling GPT-2-style generated Amazon reviews from human ones, about 9 times out of 10 on held-out data, with a short explanation of which words drove the score.
- **Not tested on newer generators** (GPT-4-class, Claude, Llama). Expect it to do much worse on their text.
- **Does not detect human deception**, paid reviews, or reviews of products never bought (see the cross-dataset check).
- **Text only.** Real review-fraud systems also use reviewer history, timing, purchase data and rating patterns.
- **A score is not proof.** About 8% of genuine reviews in the test set were flagged. Do not use it to accuse anyone.

### The earlier mistake: rule-generated labels

The project originally trained on `reviews_labeled_strong_fake.csv` (258 unique reviews), whose labels were produced by the hand-written rules in `utils.rule_based_label`. Logistic Regression, Naive Bayes and the rules themselves all scored 1.000 in 5-fold CV, against 0.601 for the majority baseline. That is label leakage: the models learned to copy five simple rules. On the real dataset above, those same rules score 0.522. This analysis is kept in Part 2 of [RESULTS.md](RESULTS.md).

---

## Folder structure

```
├── scraper.py            Scrapes Amazon reviews to reviews_scraped.csv (often blocked by Amazon)
├── scan_product.py       Scrapes and scores a product page from the command line
├── preprocess.py         Cleans text, removes stopwords, adds rule-based labels
├── train_model.py        Trains Logistic Regression + Naive Bayes, saves .pkl files
├── evaluate.py           Full evaluation (real data + leakage check), writes RESULTS.md
├── review_datasets.py    Loaders for the two public datasets (checksum-verified)
├── real_model.py         The TF-IDF + LR pipeline used by the app: build, load, predict + explain
├── inference.py          Scores one review or a CSV from the command line
├── app.py                Flask app: web page + JSON API (http://127.0.0.1:5000)
├── url_scan.py           Product-page fetch + review extraction (local only, see below)
├── static/index.html     The web page
├── render.yaml, Procfile, Dockerfile   Deployment (see DEPLOYMENT.md)
├── utils.py              Rule-based labeller, confusion-matrix plot, helpers
├── seed_dataset.py       Generates template-based sample reviews
├── manual_dataset_entry.py  Interactive helper for hand-labelling reviews
│
├── data/fake_reviews_dataset.csv.gz   Salminen et al. dataset (CC BY 4.0), see data/README.md
├── models/               review_classifier.joblib + model_card.json (made by evaluate.py --save-model)
├── tests/                pytest suites
├── reviews_labeled_strong_fake.csv   Original rule-labelled data (leakage write-up)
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
| `data/fake_reviews_dataset.csv.gz` | Salminen et al. 2022, downloaded from OSF, gzip-compressed. | From the source (CG / OR) | Yes, CC BY 4.0 allows it with attribution (4.8 MB). See [data/README.md](data/README.md). |
| `data/cache/op_spam_v1.4.zip` | Ott et al. corpus, downloaded by `evaluate.py`. | From the source (deceptive / truthful) | No, git-ignored (CC BY-NC-SA). |
| `models/review_classifier.joblib`, `models/model_card.json` | Generated by `evaluate.py --save-model`. | – | Yes, the web app needs them (1 MB). |
| `model_lr.pkl`, `model_nb.pkl`, `tfidf_vectorizer.pkl` | Generated by `train_model.py` (scikit-learn 1.9.1) from rule labels. | From the rules | Yes, small; used by `inference.py --model lr/nb` and `scan_product.py`, and by the leakage write-up. Not used by the web app. |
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
python evaluate.py        # full evaluation, writes RESULTS.md (downloads the Ott corpus once)
python evaluate.py --save-model   # also retrain and save models/review_classifier.joblib
python train_model.py     # original rule-label pipeline: retrain model_lr.pkl, model_nb.pkl, tfidf_vectorizer.pkl
python inference.py --text "Sound is clear and battery life is decent"
python inference.py --input-csv new_reviews.csv --text-column Review_Text
python app.py             # web page at http://127.0.0.1:5000
curl -X POST http://127.0.0.1:5000/api/predict-batch -H "Content-Type: application/json" -d '{"reviews": ["first review ...", "second review ..."]}'
curl -X POST http://127.0.0.1:5000/api/predict -H "Content-Type: application/json" -d '{"text": "Paste a review here, at least 20 characters"}'
```

`train_model.py` prints a train/test score too. Ignore it: it has the same leakage problem, and its single split is less reliable than the cross-validation in `evaluate.py`.

### Product-URL analysis (local only)

Start the app with the switch on, then use the **Product URL** tab:

```bash
ENABLE_URL_SCAN=1 python app.py                  # macOS / Linux / Git Bash
$env:ENABLE_URL_SCAN=1; python app.py            # PowerShell
```

The app fetches the page from your machine, keeps only text from review elements (`data-hook="review-body"`, `itemprop="reviewBody"`, `.review-text` and similar), and scores up to 50 reviews. It is switched off on the public site, and stays off on Render and Hugging Face even if the variable is set, because scraping stores from a server breaks their terms, gets blocked, and a public fetch-any-URL endpoint is a security risk (SSRF). Even locally it refuses private, local and cloud-metadata addresses, including after redirects.

**What to expect:** Amazon (tested 5 Dec 2026 on amazon.in and amazon.com) returns a CAPTCHA page to scripts, and the app says so. Sites that render reviews in the HTML work; sites that load reviews with JavaScript return "no review text found". In both cases, copy the reviews from your browser into **Many reviews**, which works everywhere, including the live site.

### Scraping scripts (local only)

`scraper.py` and `scan_product.py` fetch Amazon pages. Amazon actively blocks scrapers and its terms restrict automated access, so treat these as local experiments only; the deployed web app never scrapes. If scraping fails, use the included CSV files.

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

Python, pandas, scikit-learn, NLTK, Flask + gunicorn, requests + BeautifulSoup (local scraper only), matplotlib (confusion-matrix plots).

*Academic project, not for production use.*
