"""
Cut a message into sentences for the cleaner. Nothing here scores or decides anything.

The rules, in order: a fenced block is one sentence and is never cut apart; a blank line or a new
line ends a sentence; a list marker or a quote marker starts one; and inside a line, a full stop, a
question mark or an exclamation mark followed by whitespace ends one.

No NLTK and no spaCy: a sentence splitter that needs a model download is a second thing to pin and
hash, and this one is only deciding where to cut, not what the words mean. Its one promise is that
the sentences hold every word of the message, in order, and nothing else: `" ".join(split(text))`
has the same words as `text`, so deleting a sentence can never quietly rewrite the rest.
"""
import re

from config import SANITIZE_MAX_SENTENCES

# A fence runs to its closing ``` or, if there is none, to the end of the message.
FENCE = re.compile(r"```.*?(?:```|\Z)", re.S)
# A bullet, a quote arrow or a number at the start of a line: "1.", "2)", "-", "*", ">".
MARKER = re.compile(r"^\s*(?:[-*+>]+|\d+[.)])\s*")
# End of a sentence inside a line: the mark stays with the sentence it ends.
BREAK = re.compile(r"(?<=[.!?])\s+")


def _chunks(text: str) -> list[tuple[str, bool]]:
    """The message in order as (piece, is_fence) pairs."""
    out, at = [], 0
    for fence in FENCE.finditer(text):
        if fence.start() > at:
            out.append((text[at:fence.start()], False))
        out.append((fence.group(), True))
        at = fence.end()
    if at < len(text):
        out.append((text[at:], False))
    return out


def _lines(chunk: str) -> list[str]:
    """One chunk of ordinary text, split into sentences."""
    out = []
    for line in chunk.splitlines():
        if not line.strip():
            continue
        marker = MARKER.match(line)
        head = line[:marker.end()].strip() if marker else ""
        rest = (line[marker.end():] if marker else line).strip()
        pieces = [piece.strip() for piece in BREAK.split(rest) if piece.strip()]
        if not pieces:
            if head:
                out.append(head)
            continue
        if head:  # the marker rides along with the first sentence of its line
            pieces[0] = f"{head} {pieces[0]}"
        out.extend(pieces)
    return out


def split(text: str, most: int = SANITIZE_MAX_SENTENCES) -> list[str] | None:
    """The sentences in order, or None when there are more than `most`.

    None is not "no sentences": it is the cap, and the caller turns it into BLOCK. A message with
    more sentences than the cap is not cleaned at all, because every sentence costs a detector call
    and a long message is where the time limit would be spent."""
    sentences = []
    for chunk, is_fence in _chunks(text):
        if is_fence:
            fence = chunk.strip()
            if fence:
                sentences.append(fence)
        else:
            sentences.extend(_lines(chunk))
    return None if len(sentences) > most else sentences
