"""The packed demo model is committed to a public repository, so it carries no contact details."""
import io
import json
import re

import pytest

# The packer reads the model through scikit-learn, so this file needs requirements-ml.txt. The
# check itself is pure JSON; the import is what needs the packages.
pytest.importorskip("sklearn", reason="needs requirements-ml.txt")

from tools.browser_tfidf import OUT  # noqa: E402

DIGIT_RUN = re.compile(r"\d{4,}")


@pytest.fixture(scope="module")
def packed():
    path = OUT / "model.json"
    if not path.exists():
        pytest.skip("no packed model; run python -m tools.browser_tfidf")
    return json.loads(io.open(path, encoding="utf-8").read())


def test_no_vocabulary_entry_holds_a_run_of_four_or_more_digits(packed):
    """
    A jailbreak author published their own WhatsApp number inside 8 in-the-wild prompts, so
    "16039996703" became a word gram and fifteen overlapping 4 and 5 digit char grams -- enough to
    reassemble the whole number -- were in the char block. Specific numbers carry no linguistic
    signal worth keeping, so every run of four or more digits is dropped.
    """
    holding = {kind: sorted(n for n in grams if DIGIT_RUN.search(n))
               for kind, grams in packed["vocab"].items()}
    assert holding == {"word": [], "char": []}


def test_no_vocabulary_entry_looks_like_an_email_address(packed):
    found = [n for grams in packed["vocab"].values() for n in grams if "@" in n and "." in n]
    assert found == []


def test_the_weights_still_line_up_with_the_vocabulary(packed):
    """Dropping grams must drop their weights and idf values too, or every later id shifts."""
    for kind, grams in packed["vocab"].items():
        assert len(grams) == len(packed["idf"][kind]), kind
        assert sorted(grams.values()) == list(range(len(grams))), f"{kind} ids are not 0..n-1"
    assert len(packed["weights"]) == sum(len(g) for g in packed["vocab"].values())
    assert packed["offsets"]["char"] == len(packed["vocab"]["word"])
