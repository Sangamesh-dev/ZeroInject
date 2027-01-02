"""
The TF-IDF baseline, packed for a phone, with a parity fixture.

    venv-onnx/Scripts/python -m tools.browser_tfidf

This is a separate candidate with its own accuracy, never DeBERTa's: it is a different model and it
gets its own thresholds from data/models/thresholds.json.

The hard part is not the size, it is reproducing scikit-learn's two vectorizers exactly. The word
block tokenizes with `(?u)\\b\\w+\\b` over 1 and 2 grams; the char block is `char_wb` over 3 to 5
grams, which pads each word with a space on both sides. Both use sublinear term frequency and L2
normalisation, and the two blocks are normalised separately and then concatenated. The fixture this
writes is what the JavaScript port is checked against.
"""
import argparse
import io
import json
import sys

import numpy as np

from config import DATA
from tools.browser_export import OUT
from tools.browser_tokens import MESSAGES

MODEL = DATA / "models"


def pack(out_dir) -> dict:
    """Vocabulary as JSON, numbers as float32: float64 doubles the download for no benefit here."""
    words = json.loads(io.open(MODEL / "A.json", encoding="utf-8").read())
    arrays = np.load(MODEL / "A.npz")
    out_dir.mkdir(parents=True, exist_ok=True)
    packed = {
        "vocab": {kind: {name: i for i, name in enumerate(words[kind])} for kind in words},
        "idf": {kind: [round(float(x), 6) for x in arrays[f"idf_{kind}"]] for kind in words},
        "weights": [round(float(x), 6) for x in arrays["weights"]],
        "bias": float(arrays["bias"][0]),
        "offsets": {"word": 0, "char": len(words["word"])},
        "thresholds": json.loads(io.open(MODEL / "thresholds.json", encoding="utf-8").read())["A"],
        "settings": {"word": {"ngrams": [1, 2], "pattern": "(?u)\\\\b\\\\w+\\\\b"},
                     "char": {"ngrams": [3, 5], "analyzer": "char_wb"},
                     "sublinear_tf": True, "norm": "l2", "lowercase": True},
    }
    (out_dir / "model.json").write_text(json.dumps(packed), encoding="utf-8")
    return packed


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    from ml.baseline import load

    out_dir = OUT / "tfidf"
    packed = pack(out_dir)
    size = (out_dir / "model.json").stat().st_size
    print(f"packed the TF-IDF baseline: {size / 1_000_000:.1f} MB "
          f"({len(packed['weights'])} weights)")

    # The fixture: what Python scores for the hard messages, so the JavaScript port can be checked.
    model = load(MODEL / "A")
    texts = list(MESSAGES.values())
    scores = model.score(texts)
    fixture = {"thresholds": packed["thresholds"],
               "messages": {name: {"text": text, "score": float(score)}
                            for (name, text), score in zip(MESSAGES.items(), scores)}}
    path = OUT.parent.parent / "demo" / "tests" / "fixtures" / "tfidf.json"
    path.write_text(json.dumps(fixture, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {len(fixture['messages'])} reference scores to {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
