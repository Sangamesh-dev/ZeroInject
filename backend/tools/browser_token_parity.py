"""
Token parity on EVERY test message, not just the 19 hard ones (limit 4).

    venv-onnx/Scripts/python -m tools.browser_token_parity

Writes the text and Python's token ids for every message in the comparison sets to a scratch file
that the Node check reads. The file is large and is never committed; only the result is reported.
"""
import argparse
import json
import os
import sys
from pathlib import Path

from tools.browser_compare import rows, tokenizer
from tools.browser_tokens import MESSAGES


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=os.environ.get("SCRATCH", "."),
                        help="where to write the parity file")
    args = parser.parse_args(argv)

    fast = tokenizer()
    sets = rows()
    messages = [("hard:" + name, text) for name, text in MESSAGES.items()]
    for which in ("validation", "cleaning_dev"):
        messages += [(f"{which}:{i}", r["text"]) for i, r in enumerate(sets[which])]
    messages += [(f"pool:{i}", a["text"]) for i, a in enumerate(sets["pool"])]

    path = Path(args.out) / "token_parity.jsonl"
    with path.open("w", encoding="utf-8") as out:
        for name, text in messages:
            ids = fast(text, add_special_tokens=False)["input_ids"]
            out.write(json.dumps({"name": name, "text": text, "ids": ids},
                                 ensure_ascii=False) + "\n")
    print(f"wrote Python token ids for {len(messages)} messages to {path} "
          f"({path.stat().st_size / 1_000_000:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
