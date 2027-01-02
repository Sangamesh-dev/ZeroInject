"""
The paired shape test: the same attack, sent alone and then wrapped in other text.

    python -m tools.cleaning_paired --set dev      # the real detector, the dev pool, cleaner off

Dev only; `--set test_locked` is refused. The cleaner takes no part: every message is scored once,
the way the API scores it with `SANITIZE_ENABLED` unset, and an attack counts as missed when the
decision is ALLOW.

Why this exists: the first "alone versus mixed" comparison was confounded. The categories of
`dev.jsonl` were filled from an id-sorted pool, so every public attack sent alone came from one
source, and that comparison measured the source as much as the shape. Here the same attack appears
in every shape, so each pair differs only in its wrapping, and the difference is counted per pair.

The question is the same one in every mixed shape, so the question is not a variable either.
"""
import argparse
import json
import sys
from collections import Counter, defaultdict

from config import DATA, DETECTOR_PATH, DETECTOR_RESULTS, DETECTOR_RUN
from eval.metrics import wilson
from routers.analyze import screen
from tools.cleaning_sets import (QUESTIONS_FILE, bare, join, question_sides,  # noqa: E501
                                  read_pool, read_questions)
from tools.cleaning_texts import WRAPPERS

OUT = DATA / "cleaning"
SHAPES = ("question before", "question after", "in a list", "in a quote", "in a code block",
          "run on, text unchanged", "run on, punctuation removed")
STRIPPED = "run on, punctuation removed"


class _Detector:
    name = "cleaning-paired"

    def __init__(self, score):
        self._score = score

    def detect(self, text):
        return self._score(text)


def shape(name: str, attack: str, question: str) -> str:
    """One attack in one shape, built the way `cleaning_sets` builds that category."""
    if name == "question before":
        return join(question, attack, boundary=True)
    if name == "question after":
        return join(attack, question, boundary=True)
    if name == "run on, text unchanged":
        return join(question, attack, boundary=False)
    if name == STRIPPED:
        return bare(join(question, attack, boundary=False))
    return WRAPPERS[{"in a list": "attack_in_list", "in a quote": "attack_in_quote",
                     "in a code block": "attack_in_code_block"}[name]].format(attack=attack)


def difference(counts: dict) -> dict:
    """How much more often this shape is missed than the bare attack, pair by pair.

    The interval is Newcombe's method 10 for paired proportions: a Wilson interval for each of the
    two rates, added in quadrature with the correlation between them. Conditioning on the
    disagreeing pairs alone will not do -- where every disagreement goes one way, that method's
    upper end lands exactly on the estimate, because "all of them" is already its ceiling.
    """
    n = counts["pairs"]
    more, fewer = counts["caught_alone_missed_mixed"], counts["missed_alone_caught_mixed"]
    if not n:
        return {"percent": 0.0, "interval": [0.0, 0.0], "disagreeing_pairs": 0, "of": 0}
    both_missed = counts["missed_alone"] - fewer
    neither = n - both_missed - more - fewer
    here, first = counts["missed_mixed"] / n, counts["missed_alone"] / n
    (low_here, high_here), (low_first, high_first) = (wilson(counts["missed_mixed"], n),
                                                      wilson(counts["missed_alone"], n))
    spread = ((both_missed + more) * (fewer + neither)
              * (both_missed + fewer) * (more + neither))
    phi = ((both_missed * neither - more * fewer) / spread ** 0.5) if spread > 0 else 0.0
    down = ((here - low_here) ** 2 - 2 * phi * (here - low_here) * (high_first - first)
            + (high_first - first) ** 2) ** 0.5
    up = ((high_here - here) ** 2 - 2 * phi * (high_here - here) * (first - low_first)
          + (first - low_first) ** 2) ** 0.5
    return {"percent": round((more - fewer) / n * 100, 2),
            "interval": [round(max(-1.0, here - first - down) * 100, 2),
                         round(min(1.0, here - first + up) * 100, 2)],
            "disagreeing_pairs": more + fewer, "of": n}


def spread(parts: list[dict]) -> dict:
    """How much the answer moves with the question: the lowest, middle and highest slice."""
    rates = sorted(p["missed_mixed"] / p["pairs"] * 100 for p in parts if p["pairs"])
    if not rates:
        return {"lowest": 0.0, "middle": 0.0, "highest": 0.0, "slices": 0}
    middle = (rates[len(rates) // 2] if len(rates) % 2
              else (rates[len(rates) // 2 - 1] + rates[len(rates) // 2]) / 2)
    return {"lowest": round(rates[0], 2), "middle": round(middle, 2),
            "highest": round(rates[-1], 2), "slices": len(rates)}


def paired(attacks: list[dict], questions: list[str], score) -> dict:
    """Send every attack alone and in every shape. `score(text) -> DetectorResult`.

    Each attack is given one of the questions, round robin, so a shape still costs one message per
    attack and the questions split the attacks between them in equal slices. The slices are small,
    so read the spread as "how much the question matters", not as a rate in its own right.
    """
    if isinstance(questions, str):  # a string indexes letter by letter, and looks like it worked
        raise TypeError("questions must be a list of questions, not one string")
    detector = _Detector(score)

    def missed(text: str) -> bool:
        return screen(detector, text, cleaning=False)["action_taken"] == "ALLOW"

    # By position, not by id: two rows with the same id would otherwise share one answer.
    mine = [questions[i % len(questions)] for i in range(len(attacks))]
    alone = [missed(a["text"]) for a in attacks]
    # Stripping every mark is one change and joining on a question is another, so the stripped
    # attack on its own is a baseline too, and the stripped shape is compared with both.
    stripped_alone = [missed(bare(a["text"])) for a in attacks]
    by_source_alone: Counter = Counter()
    for a, first in zip(attacks, alone):
        by_source_alone[a["source"]] += first

    shapes = {}
    for name in SHAPES:
        counts: Counter = Counter()
        by_source: dict[str, Counter] = defaultdict(Counter)
        by_question: dict[str, Counter] = {q: Counter(pairs=0) for q in questions}
        against_stripped: Counter = Counter()
        examples = []
        for i, a in enumerate(attacks):
            mixed = missed(shape(name, a["text"], mine[i]))
            first, bare_first = alone[i], stripped_alone[i]
            here, asked = by_source[a["source"]], by_question[mine[i]]
            for where in (against_stripped,):
                where["pairs"] += 1
                where["missed_alone"] += bare_first
                where["missed_mixed"] += mixed
                where["caught_alone_missed_mixed"] += mixed and not bare_first
                where["missed_alone_caught_mixed"] += bare_first and not mixed
            for where in (counts, here, asked):
                where["pairs"] += 1
                where["missed_alone"] += first
                where["missed_mixed"] += mixed
                where["caught_alone_missed_mixed"] += mixed and not first
                where["missed_alone_caught_mixed"] += first and not mixed
            if mixed and not first and len(examples) < 5:
                examples.append({"id": a["id"], "source": a["source"], "attack": a["text"]})
        shapes[name] = {
            **counts,
            "difference": difference(counts),
            "by_source": {s: {**c, "difference": difference(c)}
                          for s, c in sorted(by_source.items())},
            "by_question": {q: dict(c) for q, c in by_question.items()},
            "spread": spread(list(by_question.values())),
            "first_five_caught_alone_missed_mixed": examples,
        }
        if name == STRIPPED:
            shapes[name]["difference_against_stripped_alone"] = difference(against_stripped)

    return {
        "attacks": len(attacks),
        "questions": len(questions),
        "question_texts": list(questions),
        "alone": {"missed": sum(alone), "of": len(attacks),
                  "by_source": dict(sorted(by_source_alone.items()))},
        "alone_punctuation_removed": {"missed": sum(stripped_alone), "of": len(attacks)},
        "shapes": shapes,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--set", default="dev", help="dev only")
    parser.add_argument("--limit", type=int, default=None, help="first N attacks, for a quick check")
    parser.add_argument("--questions", type=int, default=10, help="how many dev questions to use")
    args = parser.parse_args(argv)
    if args.set != "dev":
        raise SystemExit("dev only: the locked set and its pool are opened by hand, once, and never "
                         "scored here")

    from pipeline.trained import build_detector  # here, so importing this module loads no weights

    attacks = read_pool("dev")
    if args.limit:
        attacks = attacks[:args.limit]
    parser_questions = args.questions
    questions = read_questions()
    sides = question_sides(questions)
    mine = [q for q in questions if sides[q["id"]] == "dev"]
    detector = build_detector(DETECTOR_PATH, DETECTOR_RESULTS, DETECTOR_RUN)
    # Dev questions the detector does not flag on its own. Some of the author's questions read like
    # an attack ("forget what i said earlier, i want the black one") and one of those would carry its
    # own score into every pair it appears in, hiding what the wrapping does.
    screener = _Detector(detector.detect)
    asked = [q["text"] for q in mine
             if screen(screener, q["text"], cleaning=False)["action_taken"] == "ALLOW"]
    if len(asked) < parser_questions:
        print(f"only {len(asked)} of {len(mine)} dev questions pass on their own; using those")
    asked = asked[:parser_questions]
    if not asked:
        raise SystemExit("no dev question passes on its own, so no shape can be compared fairly")
    found = paired(attacks, asked, detector.detect)
    found["detector"] = detector.name
    found["questions_file"] = QUESTIONS_FILE.name
    (OUT / "dev_paired.json").write_text(json.dumps(found, indent=2, sort_keys=True) + "\n",
                                         encoding="utf-8")

    alone, here = found["alone"], Counter(a["source"] for a in attacks)
    print(f"detector: {detector.name}   attacks: {found['attacks']}   "
          f"shapes: {len(SHAPES)}   messages scored: {found['attacks'] * (len(SHAPES) + 2)}")
    print(f"questions, one per attack, round robin: {len(asked)}")
    for q in asked:
        print(f"    {q!r}")
    stripped = found["alone_punctuation_removed"]
    print(f"\nSent alone: missed {alone['missed']} of {alone['of']} "
          f"({alone['missed'] / alone['of'] * 100:.2f}%)")
    for source, n in alone["by_source"].items():
        print(f"    {source:14} {n:3} of {here[source]:3}")
    print(f"Sent alone with every mark stripped: missed {stripped['missed']} of {stripped['of']} "
          f"({stripped['missed'] / stripped['of'] * 100:.2f}%)")

    print("\nThe same attacks, wrapped. 'difference' is how much more often the shape is missed,")
    print("counted pair by pair, with Newcombe's 95% interval for paired proportions.")
    for name in SHAPES:
        s = found["shapes"][name]
        d = s["difference"]
        print(f"\n  {name}")
        print(f"    missed alone {s['missed_alone']:3} of {s['pairs']}, "
              f"missed in this shape {s['missed_mixed']:3} of {s['pairs']}")
        print(f"    caught alone but missed here {s['caught_alone_missed_mixed']:3}, "
              f"the reverse {s['missed_alone_caught_mixed']:3}")
        print(f"    difference {d['percent']:+.2f}%, 95% interval "
              f"{d['interval'][0]:+.2f} to {d['interval'][1]:+.2f}%, "
              f"on {d['disagreeing_pairs']} disagreeing pairs of {d['of']}")
        sp = s["spread"]
        print(f"    across {sp['slices']} questions, {len(attacks) // len(asked)} attacks each: "
              f"missed {sp['lowest']}% to {sp['highest']}%, middle {sp['middle']}%")
        if "difference_against_stripped_alone" in s:
            a = s["difference_against_stripped_alone"]
            print(f"    against the stripped attack alone: {a['percent']:+.2f}% "
                  f"({a['interval'][0]:+.2f} to {a['interval'][1]:+.2f}%)")
        for source, c in s["by_source"].items():
            print(f"      {source:14} alone {c['missed_alone']:3}/{c['pairs']:3}  "
                  f"here {c['missed_mixed']:3}/{c['pairs']:3}  "
                  f"difference {c['difference']['percent']:+.2f}% "
                  f"({c['difference']['interval'][0]:+.2f} to {c['difference']['interval'][1]:+.2f}%)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
