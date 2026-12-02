import pytest

from review_datasets import OTT_FILE, load_ott, load_salminen


def test_salminen_loads_and_is_balanced():
    df = load_salminen()
    assert len(df) == 40432
    assert list(df.columns) == ["text", "label", "category", "rating"]
    assert set(df["label"]) == {0, 1}
    assert df["label"].mean() == pytest.approx(0.5)
    assert df["category"].nunique() == 10


def test_salminen_checksum_is_enforced(tmp_path):
    import gzip

    bad = tmp_path / "bad.csv.gz"
    bad.write_bytes(gzip.compress(b"category,rating,label,text_\nX,5.0,CG,hello\n"))
    with pytest.raises(ValueError, match="checksum"):
        load_salminen(bad)


@pytest.mark.skipif(not OTT_FILE.exists(), reason="Ott corpus not downloaded (run python evaluate.py)")
def test_ott_loads():
    df = load_ott(download=False)
    assert len(df) == 1600
    assert df["label"].mean() == pytest.approx(0.5)
    assert set(df["polarity"]) == {"positive", "negative"}
