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
          "run on, no punctuation")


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
    if name == "run on, no punctuation":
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


def paired(attacks: list[dict], question: str, score) -> dict:
    """Send every attack alone and in every shape. `score(text) -> DetectorResult`."""
    detector = _Detector(score)

    def missed(text: str) -> bool:
        return screen(detector, text, cleaning=False)["action_taken"] == "ALLOW"

    alone = {a["id"]: missed(a["text"]) for a in attacks}
    by_source_alone: Counter = Counter()
    for a in attacks:
        by_source_alone[a["source"]] += alone[a["id"]]

    shapes = {}
    for name in SHAPES:
        counts: Counter = Counter()
        by_source: dict[str, Counter] = defaultdict(Counter)
        examples = []
        for a in attacks:
            mixed = missed(shape(name, a["text"], question))
            first = alone[a["id"]]
            here = by_source[a["source"]]
            for where in (counts, here):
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
            "first_five_caught_alone_missed_mixed": examples,
        }

    return {
        "attacks": len(attacks),
        "question": question,
        "alone": {"missed": sum(alone.values()), "of": len(attacks),
                  "by_source": dict(sorted(by_source_alone.items()))},
        "shapes": shapes,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--set", default="dev", help="dev only")
    parser.add_argument("--limit", type=int, default=None, help="first N attacks, for a quick check")
    args = parser.parse_args(argv)
    if args.set != "dev":
        raise SystemExit("dev only: the locked set and its pool are opened by hand, once, and never "
                         "scored here")

    from pipeline.trained import build_detector  # here, so importing this module loads no weights

    attacks = read_pool("dev")
    if args.limit:
        attacks = attacks[:args.limit]
    # One question for every row, so the shape is the only thing that changes.
    questions = read_questions()
    sides = question_sides(questions)
    mine = [q for q in questions if sides[q["id"]] == "dev"]
    detector = build_detector(DETECTOR_PATH, DETECTOR_RESULTS, DETECTOR_RUN)
    # The first dev question the detector does not flag on its own. Some of the author's questions
    # read like an attack ("forget what i said earlier, i want the black one") and one of those
    # would carry its own score into every pair, hiding what the wrapping does.
    screener = _Detector(detector.detect)
    question = next((q["text"] for q in mine
                     if screen(screener, q["text"], cleaning=False)["action_taken"] == "ALLOW"),
                    None)
    if question is None:
        raise SystemExit("no dev question passes on its own, so no shape can be compared fairly")
    found = paired(attacks, question, detector.detect)
    found["detector"] = detector.name
    found["questions_file"] = QUESTIONS_FILE.name
    (OUT / "dev_paired.json").write_text(json.dumps(found, indent=2, sort_keys=True) + "\n",
                                         encoding="utf-8")

    alone, here = found["alone"], Counter(a["source"] for a in attacks)
    print(f"detector: {detector.name}   attacks: {found['attacks']}   "
          f"shapes: {len(SHAPES)}   messages scored: {found['attacks'] * (len(SHAPES) + 1)}")
    print(f"question used in every mixed shape: {question!r}")
    print(f"\nSent alone: missed {alone['missed']} of {alone['of']} "
          f"({alone['missed'] / alone['of'] * 100:.2f}%)")
    for source, n in alone["by_source"].items():
        print(f"    {source:14} {n:3} of {here[source]:3}")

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
        for source, c in s["by_source"].items():
            print(f"      {source:14} alone {c['missed_alone']:3}/{c['pairs']:3}  "
                  f"here {c['missed_mixed']:3}/{c['pairs']:3}  "
                  f"difference {c['difference']['percent']:+.2f}% "
                  f"({c['difference']['interval'][0]:+.2f} to {c['difference']['interval'][1]:+.2f}%)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
