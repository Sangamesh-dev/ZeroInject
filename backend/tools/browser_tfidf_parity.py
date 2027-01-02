"""
Python's windowed TF-IDF score for EVERY test message, for the JavaScript port to be checked against.

    venv-onnx/Scripts/python -m tools.browser_tfidf_parity --out <dir>

Writes text, score and decision for all 9,728 messages. The file is large and is never committed;
demo/tests/tfidf-parity.mjs reads it and reports any message where the two disagree.
"""
import argparse
import io
import json
import sys
from pathlib import Path

from tools.browser_compare import rows
from tools.browser_export import decide
from tools.browser_tfidf import RUN, load_packed
from tools.browser_tokens import MESSAGES


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=".")
    args = parser.parse_args(argv)
    model, chosen = load_packed()
    sets = rows()
    messages = [("hard:" + name, text) for name, text in MESSAGES.items()]
    for which in ("validation", "cleaning_dev"):
        messages += [(f"{which}:{i}", r["text"]) for i, r in enumerate(sets[which])]
    messages += [(f"pool:{i}", a["text"]) for i, a in enumerate(sets["pool"])]

    scores = model.score([text for _, text in messages])
    path = Path(args.out) / "tfidf_parity.jsonl"
    with path.open("w", encoding="utf-8") as out:
        for (name, text), score in zip(messages, scores):
            out.write(json.dumps({"name": name, "text": text, "score": float(score),
                                  "action": decide(float(score), chosen["review"], chosen["block"])},
                                 ensure_ascii=False) + "\n")
    print(f"wrote Python scores for {len(messages)} messages to {path} "
          f"({path.stat().st_size / 1_000_000:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
