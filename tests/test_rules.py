import pytest

from utils import rule_based_label

GENUINE = (
    "The sound is clear with decent bass. Battery lasts about two days for me. "
    "Ear cushions could be softer."
)


def test_calm_detailed_review_is_genuine():
    assert rule_based_label(GENUINE, rating=4) == 0


@pytest.mark.parametrize(
    "text, rating",
    [
        ("Bad.", None),  # rule 1: shorter than 15 characters
        ("I like it a lot! Really! Truly!", None),  # rule 2: three exclamation marks
        ("good good good good good, it is good", None),  # rule 3: a word more than 4 times
        ("BEST HEADPHONES EVER BUY them", None),  # rule 4: over half the words in caps
        ("Works fine for the money", 5),  # rule 5: extreme rating and under 40 characters
    ],
)
def test_each_rule_flags_fake(text, rating):
    assert rule_based_label(text, rating) == 1


def test_short_text_with_middle_rating_is_not_rule_five():
    assert rule_based_label("Works fine for the money", 3) == 0


def test_non_string_input_does_not_crash():
    assert rule_based_label(None) in (0, 1)
