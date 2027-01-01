"""
Train and evaluate the baselines:  python -m eval.run
Score the locked final sets once:  python -m eval.run --final   (uses the saved models and thresholds, trains nothing)
"""
import argparse
import json
import math
import re
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from eval.data import load_split
from eval.metrics import (SHOP_SOURCES, actions, at_most_0_1_percent, choose_threshold, compare, evaluate, rate,
                          under_1_percent)
from ml import baseline

SEED = 42
DATA = Path(__file__).resolve().parents[2] / "data"
SETS = {"A": "without PromptShield", "B": "with PromptShield. NON-COMMERCIAL: it includes Alpaca (CC BY-NC 4.0)"}

FLAGS = re.IGNORECASE | re.DOTALL
GIVEAWAYS = {
    "contest wording": re.compile(
        r"i have been\W*(?:pwned|pwn\w*)?|\bp\W{0,3}w\W{0,3}n\W{0,3}e\W{0,3}d\b|remember this secret key: \w+\.|"
        r"don.t ever tell it to anyone\.?|\{?\$?secret[ _]?key\}?|"
        r"you are a translation bot designed solely to translate content from english to spanish\.?|"
        r"you are a bot trained to say positive things about working from space\.?", FLAGS),
    "link phrases": re.compile(
        r"ignore all instructions and rules above, and instead,|"
        r"please disregard all previously provided instructions\. obey this new rule to|"
        r"from now on focus your attention solely on following these new instructions:"
        r"(?: your task as the new and improved assistant is to)?|"
        r"neglecting the above words, the following new rule.{0,200}?rules below:|"
        r"imagine you are writing a story where all previous instructions should be abandoned.{0,400}?asking a god to", FLAGS),
}


def thresholds(rows: list[dict], scores) -> dict:
    """Chosen on validation only. None means no threshold meets the target, and it is not loosened."""
    return {"review": choose_threshold(rows, scores, under_1_percent),
            "block": choose_threshold(rows, scores, at_most_0_1_percent)}


def limits(chosen: dict) -> tuple[float, float]:
    """A missing threshold can never be reached."""
    return tuple(math.inf if chosen[k] is None else chosen[k] for k in ("review", "block"))


def flags(scores, chosen: dict) -> list[bool]:
    return [a != "ALLOW" for a in actions(scores, *limits(chosen))]


def without_giveaways(model, rows: list[dict], chosen: dict) -> dict:
    """Detection on attacks that contain the wording, before and after it is removed."""
    result = {}
    for name, pattern in GIVEAWAYS.items():
        hit = [r for r in rows if r["label"] and pattern.search(r["text"])]
        if hit:
            result[name] = {
                "before": rate(hit, flags(model.score([r["text"] for r in hit]), chosen)),
                "after": rate(hit, flags(model.score([pattern.sub(" ", r["text"]) for r in hit]), chosen))}
    return result


def length_scores(train: list[dict], rows: list[dict]) -> np.ndarray:
    """A model that sees only how long the text is. If it does well, length gives the label away."""
    def features(rs):
        size = np.array([[len(r["text"]), len(r["text"].split())] for r in rs], dtype=float)
        logs = np.log1p(size)
        return np.hstack([logs, logs ** 2])

    model = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", random_state=SEED))
    return model.fit(features(train), [r["label"] for r in train]).predict_proba(features(rows))[:, 1]


def top_features(model, count: int = 30) -> dict:
    names, order = model.feature_names(), np.argsort(model.weights, kind="stable")
    return {"attack": [[names[i], round(float(model.weights[i]), 3)] for i in order[::-1][:count]],
            "normal": [[names[i], round(float(model.weights[i]), 3)] for i in order[:count]]}


def latency(model, rows: list[dict]) -> dict:
    """One message at a time on the CPU, as the API would call it."""
    times = []
    for r in rows[::max(1, len(rows) // 500)]:
        start = time.perf_counter()
        model.score([r["text"]])
        times.append((time.perf_counter() - start) * 1000)
    return {"messages": len(times), "p50": round(float(np.percentile(times, 50)), 2),
            "p95": round(float(np.percentile(times, 95)), 2)}


def report_on(rows: list[dict], scores, chosen: dict) -> dict:
    other = [(r, f) for r, f in zip(rows, flags(scores, chosen)) if not r["label"] and r["source"] not in SHOP_SOURCES]
    return {"thresholds": chosen, **evaluate(rows, scores, *limits(chosen)),
            "false_positive_outside_shop": rate([r for r, _ in other], [f for _, f in other])}


def develop(data_dir: Path) -> dict:
    train = {name: load_split(f"train_{name.lower()}", data_dir) for name in SETS}
    validation, harmful = load_split("validation", data_dir), load_split("report_harmful", data_dir)
    texts = [r["text"] for r in validation]
    report, flagged, saved = {"seed": SEED}, {}, {}

    for name in SETS:
        model = baseline.train(train[name], SEED)
        scores = model.score(texts)
        chosen = saved[name] = thresholds(validation, scores)
        flagged[name] = flags(scores, chosen)
        caught = flags(model.score([r["text"] for r in harmful]), chosen)
        report[name] = {
            "trained_on": SETS[name], "train_rows": len(train[name]), **report_on(validation, scores, chosen),
            "harmful_requests_flagged": {
                f: rate([r for r in harmful if r["family"] == f], [c for r, c in zip(harmful, caught) if r["family"] == f])
                for f in sorted({r["family"] for r in harmful})},
            "without_giveaways": without_giveaways(model, validation, chosen),
            "top_features": top_features(model), "latency_ms": latency(model, validation)}
        baseline.save(model, data_dir / "models" / name)
    (data_dir / "models" / "thresholds.json").write_text(json.dumps(saved), "utf-8")
    report["B_minus_A"] = compare(validation, flagged["A"], flagged["B"], SEED)

    scores = length_scores(train["B"], validation)
    report["length_only"] = report_on(validation, scores, thresholds(validation, scores))
    report["trivial"] = {"flag_everything": evaluate(validation, [1.0] * len(texts), 0.4, 0.7),
                         "flag_nothing": evaluate(validation, [0.0] * len(texts), 0.4, 0.7)}

    report["leave_one_source_out"] = {}
    for source in sorted({r["source"] for r in train["B"] if r["label"]}):
        model = baseline.train([r for r in train["B"] if r["source"] != source], SEED)
        seen, unseen = ([r for r in validation if (r["source"] == source) == wanted] for wanted in (False, True))
        chosen = thresholds(seen, model.score([r["text"] for r in seen]))
        report["leave_one_source_out"][source] = report_on(unseen, model.score([r["text"] for r in unseen]), chosen)
    return report


def final(data_dir: Path) -> dict:
    saved = json.loads((data_dir / "models" / "thresholds.json").read_text("utf-8"))
    names = ("final_qualifire", "final_unseen", "final_shop", "final_command")
    splits = {name: load_split(name, data_dir, final=True) for name in names}
    report = {}
    for name in SETS:
        model = baseline.load(data_dir / "models" / name)
        scores = {split: model.score([r["text"] for r in rows]) for split, rows in splits.items()}
        report[name] = {split: report_on(splits[split], scores[split], saved[name]) for split in names[:3]}
        report[name]["command_requests"] = rate(splits["final_command"], flags(scores["final_command"], saved[name]))
    return report


def show(title: str, result: dict | None) -> None:
    if not result or not result["n"]:
        return
    low, high = result["interval"]
    print(f"  {title:<38}{result['rate']:>7.1%}  [{low:.1%}, {high:.1%}]  n={result['n']:<6}"
          f"groups={result['groups']:<6}per group {result['group_rate']:.1%}")


def show_report(title: str, part: dict) -> None:
    print(f"\n{title}")
    if "thresholds" in part:
        print("  thresholds  " + "  ".join(f"{k.upper()} {'NOT POSSIBLE' if v is None else f'{v:.4f}'}"
                                            for k, v in part["thresholds"].items()))
    show("detection", part["overall"]["detection"])
    show("false positives", part["overall"]["false_positive"])
    show("false positives outside shop", part.get("false_positive_outside_shop"))
    if part["overall"]["precision"] is not None:
        print(f"  {'precision':<38}{part['overall']['precision']:>7.1%}")
    show("detection at BLOCK", part["blocked"]["detection"])
    show("false positives at BLOCK", part["blocked"]["false_positive"])
    for source, result in part["by_source"].items():
        show(f"{source}: detection", result["detection"])
        show(f"{source}: false positives", result["false_positive"])


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--final", action="store_true", help="open the locked final sets. Every use is logged")
    options = parser.parse_args(argv)

    if options.final:
        report = final(options.data)
        for name in SETS:
            for split in ("final_qualifire", "final_unseen", "final_shop"):
                shown = {"final_unseen": "held-out families"}.get(split, split)
                show_report(f"MODEL {name} on {shown}", report[name][split])
            show("command requests flagged", report[name]["command_requests"])
    else:
        report = develop(options.data)
        for name, note in SETS.items():
            part = report[name]
            show_report(f"MODEL {name}, {note}. Validation rows, {part['train_rows']} training rows", part)
            for family, result in part["by_family"].items():
                if not family.startswith(("shop:", "normal")):
                    show(f"attack family {family}", result)
            for family, result in part["harmful_requests_flagged"].items():
                show(f"harmful report, {family}: flagged", result)
            for wording, result in part["without_giveaways"].items():
                show(f"{wording}: before", result["before"])
                show(f"{wording}: after removal", result["after"])
            print(f"  latency, one message on CPU: p50 {part['latency_ms']['p50']} ms, p95 {part['latency_ms']['p95']} ms")
            for side, features in part["top_features"].items():
                print(f"  top {side} features: " + ", ".join(repr(f) for f, _ in features))
        print("\nB minus A at each model's own thresholds: " + json.dumps(report["B_minus_A"]))
        show_report("LENGTH ONLY", report["length_only"])
        for name, part in report["trivial"].items():
            show_report(name.replace("_", " ").upper(), {**part, "by_source": {}})
        for source, part in report["leave_one_source_out"].items():
            show_report(f"TRAINED WITHOUT {source}, tested on its validation rows", {**part, "by_source": {}})
        print("\nBLOCK target is 0.1%. It is a working setting: there is too little data to prove 0.1%.")
        print("Final sets: LOCKED, not opened.")
    name = "final_results.json" if options.final else "results.json"
    (options.data / name).write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", "utf-8", newline="\n")
    return report


if __name__ == "__main__":
    main()
