"""Text comparison helpers. They are used to find copies and apply rules. The model always sees the original text."""
import re
import unicodedata

HIDDEN = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff\u00ad]")
LOOK_ALIKE = {
    **dict(zip("аеорсухіјѕһԁԛԝьвнкмтгѵɡӏ", "aeopcyxijshdqwbbhkmtrvgl")),  # Cyrillic
    **dict(zip("αβεικνορτυχγηωςσμλ", "abeikvoptuxynwcoml")),  # Greek
    **dict(zip("ϲɑ€", "cae")),
}
LEET = dict(zip("01345789@$!|6+", "oieastbgasiigt"))


def norm(text: str) -> str:
    """Lower case, no punctuation, no hidden characters, single spaces."""
    text = HIDDEN.sub("", unicodedata.normalize("NFKC", text)).casefold()
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]|_", " ", text)).strip()


def plain(text: str) -> str:
    """Undo look-alike letters and leetspeak, but keep spaces and punctuation. Words without letters are left alone."""
    text = HIDDEN.sub("", unicodedata.normalize("NFKD", text)).casefold()
    text = "".join(LOOK_ALIKE.get(c, c) for c in text if not unicodedata.combining(c))
    return re.sub(r"\S*[a-z]\S*", lambda word: "".join(LEET.get(c, c) for c in word[0]), text)


def fold(text: str) -> str:
    """Letters only, so disguised copies of one text become equal. i and l are merged because 1 can mean either."""
    return re.sub(r"[^a-z]", "", plain(text)).replace("l", "i")
