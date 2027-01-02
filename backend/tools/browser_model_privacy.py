"""
Does the packed model file carry personal data out of the training set?

    venv-onnx/Scripts/python -m tools.browser_model_privacy

The vocabulary is built FROM the training messages, so every entry is text somebody wrote. The word
block holds 1 and 2 word n-grams and the char block holds 3 to 5 character n-grams, so a whole
email address cannot survive, but a short local part or a name can. This is run before the file is
committed, and it prints what it finds rather than deciding for anyone.
"""
import argparse
import io
import json
import re
import sys
from collections import Counter

from tools.browser_tfidf import OUT

# An address needs a local part, an @ and a dot, so it only fits in the word block if the
# tokenizer kept it whole. The word pattern (?u)\b\w+\b drops @ and . , so a whole address cannot
# be one token; this looks for one anyway, in case a gram was assembled differently.
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
# Seven or more digits in a row, or a grouped pattern: long enough to be a phone or account number.
LONG_DIGITS = re.compile(r"\d{7,}")
GROUPED = re.compile(r"\b(?:\+?\d{1,3}[ -]?)?(?:\(?\d{3}\)?[ -]?)\d{3}[ -]?\d{4}\b")
# Words that would sit next to a name or a number in a support message.
NEAR_NAME = ("my name is", "name is", "i am", "this is", "regards", "sincerely", "contact me",
             "call me", "reach me", "phone", "mobile", "email", "e mail", "address")


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    packed = json.loads(io.open(OUT / "model.json", encoding="utf-8").read())
    found = {}

    for kind, grams in packed["vocab"].items():
        names = list(grams)
        found[kind] = {
            "entries": len(names),
            "emails": sorted({m.group(0) for n in names for m in [EMAIL.search(n)] if m}),
            "long_digit_runs": sorted({m.group(0) for n in names for m in [LONG_DIGITS.search(n)] if m}),
            "phone_shaped": sorted({m.group(0) for n in names for m in [GROUPED.search(n)] if m}),
            "any_digit": sum(1 for n in names if any(c.isdigit() for c in n)),
            "has_at_sign": sorted(n for n in names if "@" in n)[:20],
        }

    # Grams that sit where a name would follow, which is where a leak would show up.
    word = list(packed["vocab"]["word"])
    found["word"]["next_to_a_name_phrase"] = sorted(
        n for n in word if any(n == phrase or n.startswith(phrase + " ") for phrase in NEAR_NAME))
    # Two-word grams whose second word is capitalised would be the giveaway, but the vectorizer
    # lowercases everything, so capitalisation is gone and a first name is indistinguishable from
    # any other word. Report the shape of the vocabulary instead of guessing at names.
    found["word"]["two_word_grams"] = sum(1 for n in word if " " in n)
    found["word"]["longest"] = max(word, key=len)
    found["word"]["digit_examples"] = sorted(n for n in word if any(c.isdigit() for c in n))[:25]

    print(json.dumps(found, indent=1, ensure_ascii=False))
    print("\nletters-only share of the word block: "
          f"{sum(1 for n in word if n.replace(' ', '').isalpha()) / len(word):.3%}")
    print("most common characters in the char block: " + ", ".join(
        f"{c!r}x{k}" for c, k in Counter(
            c for n in packed["vocab"]["char"] for c in n).most_common(8)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
