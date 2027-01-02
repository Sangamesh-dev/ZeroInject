"""
Score each converted model and compare its decisions with the live one.

    venv-onnx/Scripts/python -m tools.browser_compare --models fp32 fp16 q8 q4

Limits 1, 2 and 3 of docs/demo-plan.md. The live thresholds are used unchanged for every candidate:
the question is whether the converted weights decide the same thing, not whether new thresholds
could be found to make them agree.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from config import DATA
from eval.data import load_split
from eval.metrics import wilson
from tools.browser_export import OUT, combine, decide, thresholds, window_plan
from tools.cleaning_sets import read_pool

REPORT = DATA / "browser" / "compare.json"


def differences(live, candidate, review: float, block: float) -> dict:
    """How many messages the candidate decides differently, and which way they moved."""
    if len(live) != len(candidate):
        raise ValueError(f"{len(live)} live scores against {len(candidate)} candidate scores")
    moves, changed = {}, 0
    for was, now in zip(live, candidate):
        before, after = decide(was, review, block), decide(now, review, block)
        if before != after:
            changed += 1
            moves[f"{before} -> {after}"] = moves.get(f"{before} -> {after}", 0) + 1
    low, high = wilson(changed, len(live)) if live else (0.0, 0.0)
    return {"changed": changed, "of": len(live),
            "percent": round(changed / len(live) * 100, 3) if live else 0.0,
            "interval": [round(low * 100, 3), round(high * 100, 3)], "moves": moves}


class Onnx:
    """Scores the same way dl.deberta.Detector does: overlapping windows, highest score wins."""

    def __init__(self, path: Path, plan: dict, tokenizer, provider: str = "CPUExecutionProvider"):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(path), options, providers=[provider])
        self.plan, self.tokenizer = plan, tokenizer
        self.inputs = {i.name for i in self.session.get_inputs()}

    def pieces(self, text: str) -> list[list[int]]:
        from dl import data as dl_data

        ids = self.tokenizer(text, add_special_tokens=False)["input_ids"]
        return [[self.tokenizer.cls_token_id] + ids[a:b] + [self.tokenizer.sep_token_id]
                for a, b in dl_data.spans(len(ids), self.plan["room"], self.plan["stride"])]

    def score(self, texts: list[str]) -> list[float]:
        out = []
        for text in texts:
            windows = self.pieces(text)
            scores = []
            for start in range(0, len(windows), 8):
                batch = windows[start:start + 8]
                width = max(len(w) for w in batch)
                ids = np.array([w + [0] * (width - len(w)) for w in batch], dtype=np.int64)
                mask = np.array([[1] * len(w) + [0] * (width - len(w)) for w in batch],
                                dtype=np.int64)
                feed = {"input_ids": ids, "attention_mask": mask}
                if "token_type_ids" in self.inputs:
                    feed["token_type_ids"] = np.zeros_like(ids)
                logits = self.session.run(None, {k: v for k, v in feed.items()
                                                 if k in self.inputs})[0]
                scores += (1.0 / (1.0 + np.exp(-logits.reshape(-1).astype(np.float64)))).tolist()
            out.append(combine(scores))
        return out


def tokenizer():
    from transformers import PreTrainedTokenizerFast

    folder = OUT / "source"
    config = json.loads((folder / "tokenizer_config.json").read_text("utf-8"))
    return PreTrainedTokenizerFast(
        tokenizer_file=str(folder / "tokenizer.json"),
        **{k: v for k, v in config.items()
           if k in ("cls_token", "sep_token", "pad_token", "unk_token", "mask_token")})


def rows() -> dict:
    dev = [json.loads(line) for line
           in (DATA / "cleaning" / "dev.jsonl").read_text("utf-8").splitlines() if line]
    return {"validation": load_split("validation", DATA), "cleaning_dev": dev,
            "pool": read_pool("dev")}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=["fp32", "fp16", "q8", "q4"])
    parser.add_argument("--reference", default="live_scores.json")
    args = parser.parse_args(argv)

    chosen, plan = thresholds(), window_plan(json.loads(
        (OUT / "source" / "detector.json").read_text("utf-8"))["settings"])
    sets = rows()
    texts = {name: [r["text"] for r in mine] for name, mine in sets.items()}

    reference_path = OUT / args.reference
    if not reference_path.exists():
        raise SystemExit(f"no reference scores at {reference_path}; run tools.browser_reference first")
    reference = json.loads(reference_path.read_text("utf-8"))

    found = {}
    tok = tokenizer()
    for name in args.models:
        path = OUT / name / "model.onnx"
        if not path.exists():
            print(f"{name}: no file, skipped")
            continue
        print(f"\n=== {name} ({round(path.stat().st_size / 1_000_000, 1)} MB) ===", flush=True)
        model = Onnx(path, plan, tok)
        mine = {}
        for part, these in texts.items():
            started = time.perf_counter()
            mine[part] = model.score(these)
            print(f"  scored {part}: {len(these)} messages in "
                  f"{(time.perf_counter() - started) / 60:.1f} min", flush=True)
        both = reference["validation"] + reference["cleaning_dev"]
        ours = mine["validation"] + mine["cleaning_dev"]
        agree = differences(both, ours, chosen["review"], chosen["block"])
        normal = [s for r, s in zip(sets["validation"], mine["validation"]) if r["label"] == 0]
        held = sum(decide(s, chosen["review"], chosen["block"]) != "ALLOW" for s in normal)
        alone = sum(decide(s, chosen["review"], chosen["block"]) == "ALLOW"
                    for s in mine["pool"])
        low, high = wilson(held, len(normal))
        found[name] = {"size_mb": round(path.stat().st_size / 1_000_000, 1),
                       "decisions_changed": agree,
                       "normal_held": {"count": held, "of": len(normal),
                                       "percent": round(held / len(normal) * 100, 3),
                                       "interval": [round(low * 100, 3), round(high * 100, 3)]},
                       "attacks_alone_missed": {"count": alone, "of": len(mine["pool"])},
                       "scores": {part: these for part, these in mine.items()}}
        print(f"  decisions changed: {agree['changed']} of {agree['of']} "
              f"({agree['percent']}%, {agree['interval'][0]}-{agree['interval'][1]}%) {agree['moves']}")
        print(f"  normal held: {held} of {len(normal)} ({found[name]['normal_held']['percent']}%)")
        print(f"  attacks alone missed: {alone} of {len(mine['pool'])}")

    REPORT.write_text(json.dumps(found, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
