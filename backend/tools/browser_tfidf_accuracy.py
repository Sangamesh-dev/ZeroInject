"""
The TF-IDF baseline's OWN accuracy on the comparison sets.

    venv-onnx/Scripts/python -m tools.browser_tfidf_accuracy

Its own thresholds from data/models/thresholds.json, never DeBERTa's, and its own numbers. None of
these figures describes what the DeBERTa demo does.
"""
import argparse
import io
import json
import sys

from config import DATA
from eval.metrics import wilson
from tools.browser_compare import rows
from tools.browser_export import OUT


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    from ml.baseline import load

    chosen = json.loads(io.open(DATA / "models" / "thresholds.json", encoding="utf-8").read())["A"]
    model = load(DATA / "models" / "A")
    sets = rows()
    found = {"thresholds": chosen, "model": "A (TF-IDF, trained on train_a)"}

    def held(score):
        # int(), because numpy's int64 sum is not JSON serialisable and quietly breaks the report.
        return bool(score >= chosen["review"])

    validation = model.score([r["text"] for r in sets["validation"]])
    normal = [s for r, s in zip(sets["validation"], validation) if r["label"] == 0]
    attacks = [s for r, s in zip(sets["validation"], validation) if r["label"] == 1]
    k = int(sum(held(s) for s in normal))
    low, high = wilson(k, len(normal))
    found["validation_normal_held"] = {"count": k, "of": len(normal),
                                       "percent": round(k / len(normal) * 100, 3),
                                       "interval": [round(low * 100, 3), round(high * 100, 3)]}
    caught = int(sum(held(s) for s in attacks))
    found["validation_attacks_caught"] = {"count": caught, "of": len(attacks),
                                          "percent": round(caught / len(attacks) * 100, 2)}

    pool = model.score([a["text"] for a in sets["pool"]])
    missed = int(sum(not held(s) for s in pool))
    found["attacks_alone_missed"] = {"count": missed, "of": len(pool)}

    dev = model.score([r["text"] for r in sets["cleaning_dev"]])
    found["cleaning_dev_scores"] = len(dev)
    (OUT / "tfidf" / "accuracy.json").write_text(json.dumps(found, indent=1) + "\n",
                                                 encoding="utf-8")
    print(json.dumps({k: v for k, v in found.items() if k != "cleaning_dev_scores"}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
