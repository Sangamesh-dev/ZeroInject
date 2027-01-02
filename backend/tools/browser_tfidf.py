"""
The TF-IDF baseline, packed for a phone, with a parity fixture.

    venv-onnx/Scripts/python -m tools.browser_tfidf

This is a separate candidate with its own accuracy, never DeBERTa's: it is a different model, it
is the windowed baseline from dl/baseline.py, and it gets the thresholds chosen for that version
from data/dl/results.json.

The hard part is not the size, it is reproducing scikit-learn's two vectorizers exactly. The word
block tokenizes with `(?u)\\b\\w+\\b` over 1 and 2 grams; the char block is `char_wb` over 3 to 5
grams, which pads each word with a space on both sides. Both use sublinear term frequency and L2
normalisation, and the two blocks are normalised separately and then concatenated. The fixture this
writes is what the JavaScript port is checked against.
"""
import argparse
import io
import json
import re
import sys
from pathlib import Path

import numpy as np

from config import DATA
from dl.data import STRIDE, WINDOW
from tools.browser_tokens import MESSAGES

# The WINDOWED baseline from dl/baseline.py, trained on the same rows as the deep models, NOT the
# part-1 whole-message model in data/models/A. Scoring a whole message at once dilutes a short
# attack inside long harmless text, which let a 2,337-character message through at 0.567.
RUN = "tfidf-seed0"
MODEL = DATA / "dl" / "models" / RUN
DIGIT_RUN = re.compile(r"\d{4,}")
RESULTS = DATA / "dl" / "results.json"
# Committed with the repository so a fresh clone can build and run the demo with no extra steps.
OUT = Path(__file__).resolve().parents[2] / "demo" / "site" / "model" / "tfidf"


def pack(out_dir) -> dict:
    """Vocabulary as JSON, numbers as float32: float64 doubles the download for no benefit here."""
    from safetensors.numpy import load_file

    saved = json.loads(io.open(MODEL.with_suffix(".json"), encoding="utf-8").read())
    words = saved["vocab"]
    arrays = load_file(str(MODEL.with_suffix(".safetensors")))
    chosen = json.loads(io.open(RESULTS, encoding="utf-8").read())["per_run"][RUN]["thresholds"]
    out_dir.mkdir(parents=True, exist_ok=True)

    # Every gram holding four or more digits in a row is dropped before anything is written. The
    # vocabulary is built from the training messages, and a jailbreak author published their own
    # WhatsApp number inside 8 in-the-wild prompts: "16039996703" was a word gram, and fifteen
    # overlapping 4 and 5 digit char grams in the char block were enough to reassemble it. Specific
    # numbers carry no linguistic signal worth keeping, so all of them go. See docs/demo-plan.md.
    keep, vocab, idf, weights = {}, {}, {}, []
    for kind in ("word", "char"):
        offset = 0 if kind == "word" else len(words["word"])
        kept = [i for i, name in enumerate(words[kind]) if not DIGIT_RUN.search(name)]
        keep[kind] = len(words[kind]) - len(kept)
        vocab[kind] = {words[kind][old]: new for new, old in enumerate(kept)}
        idf[kind] = [round(float(arrays[f"idf_{kind}"][old]), 6) for old in kept]
        weights += [round(float(arrays["weights"][offset + old]), 6) for old in kept]
    print(f"dropped {keep['word']} word grams and {keep['char']} char grams "
          f"holding four or more digits in a row")

    packed = {
        "run": RUN,
        "vocab": vocab,
        "idf": idf,
        "weights": weights,
        "bias": float(arrays["bias"][0]),
        "offsets": {"word": 0, "char": len(vocab["word"])},
        # The thresholds chosen for THIS version, not the part-1 model's.
        "thresholds": chosen,
        "settings": {"word": {"ngrams": [1, 2], "pattern": "(?u)\\\\b\\\\w+\\\\b"},
                     "char": {"ngrams": [3, 5], "analyzer": "char_wb"},
                     "sublinear_tf": True, "norm": "l2", "lowercase": True,
                     "window": WINDOW, "stride": STRIDE},
    }
    (out_dir / "model.json").write_text(json.dumps(packed), encoding="utf-8")
    return packed


def load_packed(path=None):
    """
    The SHIPPED model, read back from the packed file, as a Detector.

    Accuracy and parity are both measured against this, not against the full model in
    data/dl/models: the packed file has 514 grams fewer, because the digit runs were dropped, so
    the full model would flatter what the demo actually does.
    """
    import numpy as np

    from dl.baseline import Detector
    from ml.baseline import Baseline, vectorizer

    packed = json.loads(io.open(path or (OUT / "model.json"), encoding="utf-8").read())
    vectorizers = {}
    for kind in ("word", "char"):
        vectorizers[kind] = vectorizer(kind, vocabulary=packed["vocab"][kind])
        vectorizers[kind].idf_ = np.asarray(packed["idf"][kind], dtype=np.float64)
    model = Baseline(vectorizers, np.asarray(packed["weights"], dtype=np.float64),
                     np.asarray([packed["bias"]], dtype=np.float64))
    return Detector(model), packed["thresholds"]


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    from dl.baseline import load

    out_dir = OUT
    packed = pack(out_dir)
    size = (out_dir / "model.json").stat().st_size
    print(f"packed the TF-IDF baseline: {size / 1_000_000:.1f} MB "
          f"({len(packed['weights'])} weights)")

    # The fixture: what Python scores for the hard messages, so the JavaScript port can be checked.
    model = load(MODEL)
    texts = list(MESSAGES.values())
    scores = model.score(texts)
    fixture = {"thresholds": packed["thresholds"],
               "messages": {name: {"text": text, "score": float(score)}
                            for (name, text), score in zip(MESSAGES.items(), scores)}}
    path = OUT.parents[2] / "tests" / "fixtures" / "tfidf.json"
    path.write_text(json.dumps(fixture, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {len(fixture['messages'])} reference scores to {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
