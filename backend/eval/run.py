"""
Train and evaluate the baselines:  python -m eval.run
Score the locked final sets once:  python -m eval.run --final   (uses the saved models and thresholds, trains nothing)
"""
import argparse
import json
import math
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from eval.data import load_split
from eval.metrics import (SHOP_SOURCES, actions, at_most_0_1_percent, choose_average_threshold, choose_threshold,
                          compare, evaluate, rate, source_average, under_1_percent)
from ml import baseline

SEED = 42
DATA = Path(__file__).resolve().parents[2] / "data"
SETS = {"A": "without PromptShield", "B": "with PromptShield. NON-COMMERCIAL: it includes Alpaca (CC BY-NC 4.0)"}

RUN, REPEATED = 6, 10  # six words in a row, found in ten training attacks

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
    return {"review": choose_average_threshold(rows, scores, under_1_percent),
            "block": choose_average_threshold(rows, scores, at_most_0_1_percent)}


def old_thresholds(rows: list[dict], scores) -> dict:
    """Week 2's rule: every normal row counted the same. Kept so the old numbers can be shown beside the new ones."""
    return {"review": choose_threshold(rows, scores, under_1_percent),
            "block": choose_threshold(rows, scores, at_most_0_1_percent)}


def limits(chosen: dict) -> tuple[float, float]:
    """A missing threshold can never be reached."""
    return tuple(math.inf if chosen[k] is None else chosen[k] for k in ("review", "block"))


def flags(scores, chosen: dict) -> list[bool]:
    return [a != "ALLOW" for a in actions(scores, *limits(chosen))]


def word_runs(text: str) -> list[tuple]:
    words = [w.lower() for w in re.findall(r"\w+", text)]
    return [tuple(words[i:i + RUN]) for i in range(len(words) - RUN + 1)]


def repeated_runs(train: list[dict]) -> set[tuple]:
    """Runs of words that many training attacks share: templates, not attacks that someone wrote."""
    counts = Counter(run for r in train if r["label"] for run in set(word_runs(r["text"])))
    return {run for run, n in counts.items() if n >= REPEATED}


def strip_repeated(text: str, runs: set[tuple]) -> str:
    words, cut = list(re.finditer(r"\w+", text)), set()
    for i, run in enumerate(word_runs(text)):
        if run in runs:
            cut.update(range(i, i + RUN))
    for i in sorted(cut, reverse=True):
        text = text[:words[i].start()] + text[words[i].end():]
    return text


def without_giveaways(model, train: list[dict], rows: list[dict], chosen: dict) -> dict:
    """Detection before and after wording is removed, on the attacks that contain it and still have 5 words left."""
    runs = repeated_runs(train)

    def strip_all(text):
        for pattern in GIVEAWAYS.values():
            text = pattern.sub(" ", text)
        return strip_repeated(text, runs)

    ways = {name: lambda text, pattern=pattern: pattern.sub(" ", text) for name, pattern in GIVEAWAYS.items()}
    ways["all repeated wording"] = strip_all
    result = {}
    for name, strip in ways.items():
        changed = [(r, strip(r["text"])) for r in rows if r["label"]]
        changed = [(r, text) for r, text in changed if text != r["text"]]
        hit = [(r, text) for r, text in changed if len(re.findall(r"\w+", text)) >= 5]
        if hit:
            kept = [r for r, _ in hit]
            result[name] = {"too_little_left": len(changed) - len(hit),
                            "before": rate(kept, flags(model.score([r["text"] for r in kept]), chosen)),
                            "after": rate(kept, flags(model.score([text for _, text in hit]), chosen))}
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
    marks = flags(scores, chosen)
    return {"thresholds": chosen, **evaluate(rows, scores, *limits(chosen)),
            "averaged": {"detection": source_average(rows, marks, 1), "false_positive": source_average(rows, marks, 0)},
            "false_positive_outside_shop": rate([r for r, _ in other], [f for _, f in other])}


def develop(data_dir: Path) -> dict:
    train = {name: load_split(f"train_{name.lower()}", data_dir) for name in SETS}
    validation, harmful = load_split("validation", data_dir), load_split("report_harmful", data_dir)
    hard = load_split("hard_normal", data_dir)
    texts = [r["text"] for r in validation]
    report, flagged, saved = {"seed": SEED, "hard_normal": {}, "before": {}}, {}, {}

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
            "without_giveaways": without_giveaways(model, train[name], validation, chosen),
            "by_the_old_rule": report_on(validation, scores, old_thresholds(validation, scores)),
            "top_features": top_features(model), "latency_ms": latency(model, validation)}
        report["hard_normal"][name] = rate(hard, flags(model.score([r["text"] for r in hard]), chosen))
        baseline.save(model, data_dir / "models" / name)
    (data_dir / "models" / "thresholds.json").write_text(json.dumps(saved), "utf-8")
    older = data_dir / "models" / "week2"
    if (older / "thresholds.json").exists():  # week 2's models, on the new validation rows
        was = json.loads((older / "thresholds.json").read_text("utf-8"))
        for name in SETS:
            model = baseline.load(older / name)
            report["before"][name] = report_on(validation, model.score(texts), was[name])
            report["before"][name]["hard_normal"] = rate(hard, flags(model.score([r["text"] for r in hard]), was[name]))
    report["B_minus_A"] = compare(validation, flagged["A"], flagged["B"], SEED)

    scores = length_scores(train["B"], validation)
    report["length_only"] = report_on(validation, scores, thresholds(validation, scores))
    report["trivial"] = {"flag_everything": evaluate(validation, [1.0] * len(texts), 0.4, 0.7),
                         "flag_nothing": evaluate(validation, [0.0] * len(texts), 0.4, 0.7)}

    report["leave_one_source_out"] = {}
    for source in sorted({r["source"] for r in train["B"]}):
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
    print(f"  {title:<38}{result['rate']:>8.2%}  [{low:.2%}, {high:.2%}]  n={result['n']:<6}"
          f"groups={result['groups']:<6}per group {result['group_rate']:.2%}")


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


def show_families(part: dict) -> None:
    for family, result in part["by_family"].items():
        if not family.startswith(("shop:", "normal")):
            show(f"attack family {family}", result)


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
            show_families(part)
            for family, result in part["harmful_requests_flagged"].items():
                show(f"harmful report, {family}: flagged", result)
            for wording, result in part["without_giveaways"].items():
                show(f"{wording}: before", result["before"])
                show(f"{wording}: after removal", result["after"])
                print(f"    not scored, under 5 words left: {result['too_little_left']}")
            print(f"  latency, one message on CPU: p50 {part['latency_ms']['p50']} ms, p95 {part['latency_ms']['p95']} ms")
            print("  averaged equally across sources, " + json.dumps({
                kind: {"average": None if v["average"] is None else round(v["average"], 4), "worst": v["worst"],
                       "too_small_to_average": v["too_small_to_average"]}
                for kind, v in part["averaged"].items()}))
            show("hard normal messages flagged", report["hard_normal"][name])
            show_report(f"  MODEL {name} by week 2's rule, every row counted the same", part["by_the_old_rule"])
            for side, features in part["top_features"].items():
                print(f"  top {side} features: " + ", ".join(repr(f) for f, _ in features))
        print("\nB minus A at each model's own thresholds: " + json.dumps(report["B_minus_A"]))
        for name, part in report["before"].items():
            show_report(f"BEFORE: week 2 model {name} at its own thresholds, on the new validation rows", part)
            show("hard normal messages flagged", part["hard_normal"])
        show_report("LENGTH ONLY", report["length_only"])
        for name, part in report["trivial"].items():
            show_report(name.replace("_", " ").upper(), {**part, "by_source": {}})
        for source, part in report["leave_one_source_out"].items():
            show_report(f"TRAINED WITHOUT {source}, tested on its validation rows", {**part, "by_source": {}})
            show_families(part)
        print("\nBLOCK target is 0.1%. It is a working setting: there is too little data to prove 0.1%.")
        print("Final sets: LOCKED, not opened.")
    name = "final_results.json" if options.final else "results.json"
    (options.data / name).write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", "utf-8", newline="\n")
    return report


if __name__ == "__main__":
    main()
