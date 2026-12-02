import pandas as pd

from preprocess import load_and_clean, preprocess_dataframe, preprocess_text


def test_lowercases_and_strips_punctuation_and_digits():
    assert preprocess_text("GREAT Sound!!! 10/10") == "great sound"


def test_removes_stopwords_and_single_letters():
    assert preprocess_text("This is a very good x product") == "good product"


def test_empty_and_missing_values_become_empty_string():
    assert preprocess_text("") == ""
    assert preprocess_text(None) == ""
    assert preprocess_text(float("nan")) == ""


def test_non_string_input_is_converted():
    assert preprocess_text(12345) == ""


def test_load_and_clean_drops_blank_and_duplicate_reviews(tmp_path):
    csv = tmp_path / "r.csv"
    pd.DataFrame(
        {"Review_Text": ["Nice sound", "Nice sound", "   ", None, "Solid build"], "Label": [0, 0, 1, 1, 0]}
    ).to_csv(csv, index=False)

    df = load_and_clean(str(csv))

    assert list(df["Review_Text"]) == ["Nice sound", "Solid build"]
    assert {"Rating", "Verified", "Date"} <= set(df.columns)


def test_preprocess_dataframe_drops_rows_that_clean_to_nothing():
    df = pd.DataFrame({"Review_Text": ["the and of", "Battery lasts long"]})

    out = preprocess_dataframe(df)

    assert list(out["Cleaned_Text"]) == ["battery lasts long"]
