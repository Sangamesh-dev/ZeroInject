"""
Take personal details out of a message before it is stored.

The detector scores the original text; only the copy that is written to the database is redacted,
so an attack is still readable in the log while a customer's email address is not.

What this catches: email addresses (accents included), IBANs, and runs of digits long enough to be
a card or a phone number, however they are grouped -- by spaces, dots, slashes, brackets or dashes
-- and wherever they end, including against a full stop or a bracket.

What it does NOT catch: names, postal addresses, dates of birth, and anything written in words
("four one one one ..."). Treat the log as still holding personal data.

What it over-catches, on purpose, because leaving digits behind is the worse mistake:
  * a long order or tracking number becomes [card] or [phone]: nothing here can tell a 16-digit
    order number from a card, so any run of 13 or more digits is treated as a card, and 7 to 15
    digits as a phone number;
  * a string shaped like an IBAN (two letters, two digits, then 11 or more letters and digits)
    becomes [iban], even if it is a product code.
Two kinds of digit run are left alone, because they are common in a shop chat and are not personal:
a date or timestamp (24/12/2026, 2026-12-24 10:30, 24/12/2026 10:30:45), and any run with no three
digits in a row, such as a size list ("sizes 8 10 12 14 16") or a bare time.
"""
import re

# Up to two separators between digits, so "4111  1111" and "(01) 234" stay one number. The escapes
# are an en dash and an em dash, which word processors and phones put in place of a typed hyphen.
SEPARATOR = r"[\s.()/_:\u2013\u2014-]{0,2}"

EMAIL = re.compile(r"[^\s@<>(),;:]+@[^\s@<>(),;:]+\.\w{2,}")
# Two letters, two digits, then 11 to 30 more, optionally spaced in groups. Length checked below.
IBAN = re.compile(r"(?<![A-Za-z0-9])[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]){11,30}(?![A-Za-z0-9])")
# 13 digits or more: a card, and also any longer run, which is why there is no upper bound. A card
# is matched before a phone number, because sixteen digits are both and the card matters more.
CARD = re.compile(rf"(?<![\d.])\d(?:{SEPARATOR}\d){{12,}}(?!\d)")
# 7 to 15 digits: the international phone range.
PHONE = re.compile(rf"(?<![\d.@])\+?\d(?:{SEPARATOR}\d){{6,14}}(?!\d)")
DAY = r"(?:\d{1,2}[./-]\d{1,2}[./-]\d{2,4}|\d{4}[./-]\d{1,2}[./-]\d{1,2})"
CLOCK = r"(?:\d{1,2}:\d{2}(?::\d{2})?)"
DATE = re.compile(rf"{DAY}(?:[ T]{CLOCK})?|{CLOCK}")
# A phone number or a card always has three digits in a row somewhere. A size list does not.
THREE_IN_A_ROW = re.compile(r"\d{3}")


def _number(label: str):
    """Replace a run of digits, unless it is a date, a time, or has no three digits in a row."""

    def replace(match: re.Match) -> str:
        found = match.group()
        if DATE.fullmatch(found) or not THREE_IN_A_ROW.search(found):
            return found
        return label

    return replace


def _iban(match: re.Match) -> str:
    """An IBAN is 15 to 34 letters and digits. Anything else keeps its own text."""
    found = match.group()
    return "[iban]" if 15 <= len(found.replace(" ", "")) <= 34 else found


def redact(text: str) -> str:
    """Email, then IBAN, then card, then phone: each runs on what the one before it left."""
    if not text:
        return text
    found = EMAIL.sub("[email]", text)
    found = IBAN.sub(_iban, found)
    found = CARD.sub(_number("[card]"), found)
    return PHONE.sub(_number("[phone]"), found)
