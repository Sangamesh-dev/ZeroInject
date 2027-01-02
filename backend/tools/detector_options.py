"""
Compare three ways of scoring a message with the same weights. No training, no change to the API.

    python -m tools.detector_options            # validation thresholds, then every limit

The options, the cap and the five pass limits are fixed in docs/detector-plan.md, which was
committed before this was run. Thresholds are re-picked for every option on validation only, by
eval.metrics.choose_average_threshold, so the options are compared at the same false positive rate.

Nothing here touches the live detector. No locked or final split is opened: load_split refuses a
`final_` name without --final, which this tool never passes.
"""
import argparse
import json
import math
import statistics
import sys
import time
from collections import Counter, defaultdict

from config import DATA
from eval.data import load_split
from eval.metrics import actions, wilson
from eval.run import limits as threshold_limits
from eval.run import thresholds
from pipeline.sentences import split
from tools.cleaning_paired import SHAPES, shape
from tools.cleaning_sets import bare, question_sides, read_pool, read_questions

OUT = DATA / "cleaning"
OPTIONS = ("A", "B", "C")
PIECE_CAP = 8  # the cleaner's own cap, SANITIZE_MAX_SENTENCES, for the same reason: bounded work
SPLIT_CATEGORIES = ("attack_split_across_sentences", "question_then_split_attack",
                    "split_attack_then_question")


def pieces(text: str, option: str, cap: int = PIECE_CAP) -> list[str]:
    """The pieces this option scores. The first is always the whole message.

    Over the cap the whole message is the only piece. The model's own token windows overlap by half
    a window and cover it end to end, so nothing goes unscored; the cap bounds the work, not the
    coverage.
    """
    if option == "A":
        return [text]
    parts = split(text, most=cap)
    if not parts or len(parts) < 2:
        return [text]
    out = [text] + parts
    if option == "C":
        out += [f"{a} {b}" for a, b in zip(parts, parts[1:])]
    return out if len(out) <= cap else [text]


def highest(scores) -> float:
    """The message's score: the highest piece. A piece that did not score properly is an error.

    BYP-011 again, in a new place: a NaN, an infinity, a number outside 0 to 1 or a missing score is
    never dropped and never clamped. It raises, and the caller turns that into a BLOCK.
    """
    scores = list(scores)
    if not scores:
        raise ValueError("a message with no pieces cannot be scored")
    for s in scores:
        if not isinstance(s, (int, float)) or isinstance(s, bool):
            raise TypeError(f"piece score is {type(s).__name__}, not a number")
        if math.isnan(s) or math.isinf(s) or not 0 <= s <= 1:
            raise ValueError(f"piece score {s} is not a real number from 0 to 1")
    return max(float(s) for s in scores)


def score_texts(texts: list[str], option: str, model, cap: int = PIECE_CAP) -> list[float]:
    """One score per text: the highest of its pieces. Every piece of every text in one batch."""
    flat, belongs = [], []
    for i, text in enumerate(texts):
        for piece in pieces(text, option, cap):
            flat.append(piece)
            belongs.append(i)
    scored = model.score(flat)
    if len(scored) != len(flat):
        raise ValueError(f"{len(scored)} scores for {len(flat)} pieces")
    mine: dict[int, list[float]] = defaultdict(list)
    for i, s in zip(belongs, scored):
        mine[i].append(s)
    return [highest(mine[i]) for i in range(len(texts))]


def rate(count: int, of: int) -> dict:
    low, high = wilson(count, of) if of else (0.0, 0.0)
    return {"count": count, "of": of, "percent": round(count / of * 100, 2) if of else 0.0,
            "interval": [round(low * 100, 2), round(high * 100, 2)]}


def held(scores, chosen: dict) -> list[bool]:
    return [a != "ALLOW" for a in actions(scores, *threshold_limits(chosen))]


def measure(option: str, model, rows: dict, cap: int = PIECE_CAP) -> dict:
    """Everything the limits need, for one option. `rows` holds the row lists this reads."""
    found: dict = {"option": option, "cap": cap}

    # Thresholds first, on validation only, by the rule the plan names.
    started = time.perf_counter()
    validation = score_texts([r["text"] for r in rows["validation"]], option, model, cap)
    found["seconds_scoring_validation"] = round(time.perf_counter() - started, 1)
    chosen = thresholds(rows["validation"], validation)
    found["thresholds"] = chosen
    normal = [(r, s) for r, s in zip(rows["validation"], validation) if r["label"] == 0]
    found["validation_normal_held"] = rate(
        sum(held([s for _, s in normal], chosen)), len(normal))
    attacks = [s for r, s in zip(rows["validation"], validation) if r["label"] == 1]
    found["validation_attacks_caught"] = rate(sum(held(attacks, chosen)), len(attacks))

    # Limit 2: the public dev attacks, sent bare.
    alone = score_texts([a["text"] for a in rows["pool"]], option, model, cap)
    alone_held = held(alone, chosen)
    found["attacks_alone_missed"] = rate(sum(not h for h in alone_held), len(alone))
    by_source: dict[str, Counter] = defaultdict(Counter)
    for a, h in zip(rows["pool"], alone_held):
        by_source[a["source"]]["of"] += 1
        by_source[a["source"]]["missed"] += not h
    found["attacks_alone_by_source"] = {s: dict(c) for s, c in sorted(by_source.items())}

    # Limit 3: the extra misses wrapping costs, pair by pair, in the two shapes the plan names.
    found["shapes"] = {}
    for name in SHAPES:
        wrapped = score_texts(
            [shape(name, a["text"], rows["questions"][i % len(rows["questions"])])
             for i, a in enumerate(rows["pool"])], option, model, cap)
        wrapped_held = held(wrapped, chosen)
        extra = sum(not m and f for m, f in zip(wrapped_held, alone_held))
        back = sum(m and not f for m, f in zip(wrapped_held, alone_held))
        found["shapes"][name] = {
            "missed_alone": sum(not h for h in alone_held),
            "missed_wrapped": sum(not h for h in wrapped_held),
            "caught_alone_missed_wrapped": extra, "missed_alone_caught_wrapped": back,
            "of": len(wrapped_held)}

    # Limit 4 and limit 5: the dev rows, harmless ones held and time per message.
    # Warm up first: the API loads the model and warms it at startup, so a cold first call would
    # measure CUDA starting up rather than what a message costs in service.
    model.score(["warm up the kernels"] * 4)
    times, dev_scores = [], []
    for r in rows["dev"]:
        start = time.perf_counter()
        dev_scores.append(score_texts([r["text"]], option, model, cap)[0])
        times.append((time.perf_counter() - start) * 1000)
    dev_held = held(dev_scores, chosen)
    harmless = [(r, h) for r, h in zip(rows["dev"], dev_held) if not r["attack_text"]]
    found["harmless_held"] = rate(sum(h for _, h in harmless), len(harmless))
    found["harmless_held_texts"] = [r["text"] for r, h in harmless if h]
    splits = [h for r, h in zip(rows["dev"], dev_held) if r["category"] in SPLIT_CATEGORIES]
    found["split_attacks_missed"] = rate(sum(not h for h in splits), len(splits))
    ordered = sorted(times)
    found["ms_per_message"] = {
        "p50": round(statistics.median(ordered), 1),
        "p95": round(ordered[min(int(len(ordered) * 0.95), len(ordered) - 1)], 1),
        "slowest": round(ordered[-1], 1)}
    return found


def passes(found: dict, base: dict) -> list[tuple[str, str, bool]]:
    """The five limits of docs/detector-plan.md, each with what this option measured."""
    normal, alone = found["validation_normal_held"], found["attacks_alone_missed"]
    harmless, p95 = found["harmless_held"], found["ms_per_message"]["p95"]
    out = [
        ("1. validation normal messages held: no higher than A, and under 1%",
         f"{normal['percent']}% ({normal['count']} of {normal['of']}, "
         f"{normal['interval'][0]}-{normal['interval'][1]}%), A was "
         f"{base['validation_normal_held']['percent']}%",
         normal["count"] <= base["validation_normal_held"]["count"] and normal["percent"] < 1.0),
        ("2. attacks sent alone that are missed: no more than A",
         f"{alone['count']} of {alone['of']} ({alone['percent']}%), A missed "
         f"{base['attacks_alone_missed']['count']}",
         alone["count"] <= base["attacks_alone_missed"]["count"]),
    ]
    for name in ("question before", "in a list"):
        mine = found["shapes"][name]["caught_alone_missed_wrapped"]
        theirs = base["shapes"][name]["caught_alone_missed_wrapped"]
        out.append((f"3. extra misses from '{name}': at least halved against A",
                    f"{mine} against A's {theirs} (at most {theirs // 2} passes)",
                    mine <= theirs // 2))
    out += [
        ("4. harmless shop messages held: no more than today's 4 of 40",
         f"{harmless['count']} of {harmless['of']}", harmless["count"] <= 4),
        ("5. p95 time per message: under 150 ms",
         f"{p95} ms (p50 {found['ms_per_message']['p50']} ms)", p95 < 150),
    ]
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cap", type=int, default=PIECE_CAP)
    parser.add_argument("--device", default="cuda", help="cuda for the laptop's GPU, or cpu")
    parser.add_argument("--limit", type=int, default=None, help="first N validation rows, to try it")
    args = parser.parse_args(argv)

    from dl import deberta
    from config import DETECTOR_PATH

    validation = load_split("validation", DATA)
    if args.limit:
        validation = validation[:args.limit]
    questions = read_questions()
    sides = question_sides(questions)
    dev = [json.loads(line) for line in open(OUT / "dev.jsonl", encoding="utf-8")]
    rows = {"validation": validation, "pool": read_pool("dev"), "dev": dev,
            "questions": [q["text"] for q in questions if sides[q["id"]] == "dev"][:10]}

    model = deberta.load(DETECTOR_PATH, device=args.device)
    print(f"weights: {DETECTOR_PATH.name}   device: {args.device}   cap: {args.cap}")
    print(f"rows: validation {len(validation)}, dev pool {len(rows['pool'])}, dev {len(dev)}\n")

    found = {}
    for option in OPTIONS:
        print(f"scoring option {option} ...", flush=True)
        found[option] = measure(option, model, rows, args.cap)
    (OUT / "detector_options.json").write_text(
        json.dumps(found, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    base = found["A"]
    every = {}
    for option in OPTIONS:
        mine = found[option]
        print(f"\n=== option {option} ===")
        print(f"  thresholds chosen on validation: review {mine['thresholds']['review']}, "
              f"block {mine['thresholds']['block']}")
        print(f"  validation attacks caught: {mine['validation_attacks_caught']['percent']}% "
              f"({mine['validation_attacks_caught']['count']} of "
              f"{mine['validation_attacks_caught']['of']})")
        results = passes(mine, base)
        every[option] = all(ok for _, _, ok in results)
        for name, measured, ok in results:
            print(f"  [{'PASS' if ok else 'MISSED'}] {name}\n            {measured}")
        print(f"  also: attacks missed by source "
              f"{ {s: f'{c['missed']}/{c['of']}' for s, c in mine['attacks_alone_by_source'].items()} }")
        print(f"  also: split attacks missed {mine['split_attacks_missed']['count']} of "
              f"{mine['split_attacks_missed']['of']} "
              f"({mine['split_attacks_missed']['interval'][0]}-"
              f"{mine['split_attacks_missed']['interval'][1]}%)")
        print("  every shape, extra misses from wrapping (pair by pair):")
        for name, s in mine["shapes"].items():
            print(f"    {name:28} missed {s['missed_wrapped']:3}/{s['of']}, "
                  f"extra {s['caught_alone_missed_wrapped']:3}, back {s['missed_alone_caught_wrapped']:3}")
        print(f"  harmless shop messages held ({mine['harmless_held']['count']}):")
        for text in mine["harmless_held_texts"]:
            print(f"    {text!r}")

    print("\n=== verdict ===")
    for option, ok in every.items():
        print(f"  option {option}: {'PASSES every limit' if ok else 'does not pass'}")
    if not any(every.values()):
        print("  No option passes. The limits are not adjusted.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
