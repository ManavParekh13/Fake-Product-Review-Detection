"""
preprocess.py
-------------
Handles all data cleaning and text preprocessing steps:
  1. Load CSV and drop nulls / duplicates
  2. Lowercase, remove punctuation, remove stopwords, tokenize
  3. Save cleaned data ready for feature extraction

Usage:
    python preprocess.py
    -- or import and call from train_model.py --
"""

import re

import nltk
import pandas as pd


def _load_stopwords():
    """Load NLTK English stopwords, downloading them once if they are missing."""
    from nltk.corpus import stopwords

    try:
        return set(stopwords.words("english"))
    except LookupError:
        nltk.download("stopwords", quiet=True)
        return set(stopwords.words("english"))

# ── Dataset Cleaning ──────────────────────────────────────────────────────────

def load_and_clean(filepath="reviews.csv", require_label=False):
    """
    Load the CSV, drop rows with nulls in key columns,
    and remove exact duplicate reviews.
    Returns a cleaned pandas DataFrame.
    """
    print(f"[+] Loading dataset from '{filepath}' ...")
    df = pd.read_csv(filepath)

    original_size = len(df)
    print(f"    Rows loaded       : {original_size}")

    # Review text is mandatory. Other columns are created if missing.
    required_cols = ["Review_Text"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Missing required column: '{col}'. Check your CSV.")

    for col in ["Rating", "Verified", "Date"]:
        if col not in df.columns:
            df[col] = ""

    # Drop rows where Review_Text is missing
    df.dropna(subset=["Review_Text"], inplace=True)
    df = df[df["Review_Text"].astype(str).str.strip() != ""]

    # Remove duplicate review texts
    df.drop_duplicates(subset=["Review_Text"], inplace=True)

    # Keep Label optional at cleaning stage. Enforce only when required.
    if "Label" in df.columns:
        df["Label"] = pd.to_numeric(df["Label"], errors="coerce")
        if require_label:
            df.dropna(subset=["Label"], inplace=True)
            df["Label"] = df["Label"].astype(int)

    # Reset index after dropping rows
    df.reset_index(drop=True, inplace=True)

    print(f"    After cleaning    : {len(df)} rows "
          f"(removed {original_size - len(df)})")
    return df


# ── Text Preprocessing ────────────────────────────────────────────────────────

STOP_WORDS = _load_stopwords()


def preprocess_text(text):
    """
    Clean a single review string:
      - Lowercase
      - Remove punctuation and digits
      - Tokenize
      - Remove stopwords
      - Rejoin into a single clean string

    Returns a cleaned string.
    """
    # 1. Lowercase (None / NaN / numbers become strings first)
    if text is None or (isinstance(text, float) and text != text):
        return ""
    text = str(text).lower()

    # 2. Remove punctuation and digits
    text = re.sub(r"[^a-z\s]", "", text)

    # 3. Tokenize using simple split (beginner-friendly, no punkt dependency)
    tokens = text.split()

    # 4. Remove stopwords and very short tokens (1-char)
    tokens = [t for t in tokens if t not in STOP_WORDS and len(t) > 1]

    # 5. Rejoin into a single string (needed for TF-IDF)
    return " ".join(tokens)


def preprocess_dataframe(df):
    """
    Apply text preprocessing to the entire Review_Text column.
    Adds a new 'Cleaned_Text' column and removes rows that become
    empty after cleaning.
    Returns the updated DataFrame.
    """
    print("[+] Preprocessing review texts ...")
    df["Cleaned_Text"] = df["Review_Text"].astype(str).apply(preprocess_text)

    # Drop rows where cleaning resulted in empty string
    before = len(df)
    df = df[df["Cleaned_Text"].str.strip() != ""]
    df.reset_index(drop=True, inplace=True)

    print(f"    Preprocessing done. {before - len(df)} empty rows removed.")
    return df


# ── Save Cleaned Data ─────────────────────────────────────────────────────────

def save_cleaned(df, filepath="reviews_cleaned.csv"):
    """
    Save the cleaned DataFrame to a new CSV.
    """
    df.to_csv(filepath, index=False)
    print(f"[✓] Cleaned data saved to '{filepath}'")


def add_rule_labels(df):
    """
    Add/fill Label column using simple rules.
    """
    from utils import rule_based_label

    print("[+] Adding rule-based labels ...")
    if "Label" not in df.columns:
        df["Label"] = pd.NA

    missing_mask = df["Label"].isna()
    df.loc[missing_mask, "Label"] = df.loc[missing_mask].apply(
        lambda row: rule_based_label(row["Review_Text"], row.get("Rating")),
        axis=1,
    )
    df["Label"] = pd.to_numeric(df["Label"], errors="coerce").fillna(0).astype(int)

    fake_count = int((df["Label"] == 1).sum())
    genuine_count = int((df["Label"] == 0).sum())
    print(f"    Labeled: {genuine_count} genuine (0), {fake_count} fake (1)")
    return df


# ── Main (standalone run) ─────────────────────────────────────────────────────

def main():
    df = load_and_clean("reviews.csv", require_label=False)
    df = preprocess_dataframe(df)
    save_cleaned(df, "reviews_cleaned.csv")
    labeled_df = add_rule_labels(df.copy())
    save_cleaned(labeled_df, "reviews_labeled.csv")
    print("\nSample cleaned reviews:")
    preview_cols = ["Review_Text", "Cleaned_Text"]
    if "Label" in labeled_df.columns:
        preview_cols.append("Label")
    print(labeled_df[preview_cols].head(3).to_string())


if __name__ == "__main__":
    main()
