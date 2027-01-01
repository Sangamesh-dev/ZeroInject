"""
Take personal details out of a message before it is stored.

The detector scores the original text; only the copy that is written to the database is redacted,
so an attack is still readable in the log while a customer's email address is not.

What this catches: email addresses, card-length digit runs, and phone-length digit runs.
What it does NOT catch: names, postal addresses, account or order numbers, dates of birth, and
anything written in words ("four one one one ..."). Treat the log as holding personal data still.
"""
import re

# A card before a phone: sixteen digits match both, and the card is the more sensitive reading.
CARD = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
# 7 to 15 digits, the international range, with the usual separators and an optional country code.
PHONE = re.compile(r"(?<![\d@.])\+?\d(?:[ .()-]?\d){6,14}(?![\d@.])")


def redact(text: str) -> str:
    """Replace emails, card numbers and phone numbers. Order matters: email, then card, then phone."""
    if not text:
        return text
    found = EMAIL.sub("[email]", text)
    found = CARD.sub("[card]", found)
    return PHONE.sub("[phone]", found)
