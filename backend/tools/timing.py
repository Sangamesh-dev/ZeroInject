"""
Time the scoring options against each other fairly.

    python -m tools.timing --repeats 3

The first measurement of detector_options ran A, then B, then C, each option over the whole dev set
in one block. That gave A the cold kernels: option A came out at a p95 of 199 ms and option B, which
does all of A's forward passes and the sentences' as well, came out at 144 ms. A threshold cannot
make scoring cheaper -- it is applied after every piece is scored -- so the gap was the measurement,
not the work. This module fixes the method: warm up on the longest message first, then interleave the
options message by message so no option is ever systematically first, repeat the whole thing, and
report the median repeat.
"""
import argparse
import json
import statistics
import sys
import time

from config import DATA, DETECTOR_PATH
from tools.detector_options import OPTIONS, PIECE_CAP, score_texts

OUT = DATA / "cleaning"


def order(rows: int, options, repeats: int = 3) -> list[tuple[int, str, int]]:
    """(repeat, option, row) in the order to measure: every option on every row, first place
    rotating with the row so none of them always gets the cold cache."""
    options = list(options)
    plan = []
    for repeat in range(repeats):
        for i in range(rows):
            turn = (i + repeat) % len(options)
            rotated = options[turn:] + options[:turn]
            plan += [(repeat, option, i) for option in rotated]
    return plan


def summarise(samples: dict, options, repeats: int = 3) -> dict:
    """Per option: the p50 and p95 of each repeat, and the median repeat as the figure to quote."""
    found = {}
    for option in options:
        mine = {i: ms for (o, i), ms in samples.items() if o == option}
        for i, ms in mine.items():
            if len(ms) != repeats:
                raise ValueError(f"option {option} row {i}: {len(ms)} times for {repeats} repeats")
        per_repeat_50, per_repeat_95 = [], []
        for repeat in range(repeats):
            this = sorted(ms[repeat] for ms in mine.values())
            per_repeat_50.append(round(statistics.median(this), 1))
            per_repeat_95.append(round(this[min(int(len(this) * 0.95), len(this) - 1)], 1))
        found[option] = {
            "p50_per_repeat": per_repeat_50, "p95_per_repeat": per_repeat_95,
            "p50": statistics.median(per_repeat_50), "p95": statistics.median(per_repeat_95),
            "messages": len(mine)}
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cap", type=int, default=PIECE_CAP)
    args = parser.parse_args(argv)

    from dl import deberta

    rows = [json.loads(line) for line in open(OUT / "dev.jsonl", encoding="utf-8")]
    texts = [r["text"] for r in rows]
    model = deberta.load(DETECTOR_PATH, device=args.device)

    # Warm up on the longest message under the heaviest option, so the many-window path is compiled
    # and the caches are hot before anything is timed. The old run warmed up on four short strings.
    longest = max(texts, key=len)
    for _ in range(3):
        score_texts([longest], "C", model, args.cap)
        score_texts([texts[0]], "A", model, args.cap)

    samples: dict = {}
    plan = order(len(texts), OPTIONS, args.repeats)
    for n, (repeat, option, i) in enumerate(plan):
        start = time.perf_counter()
        score_texts([texts[i]], option, model, args.cap)
        samples.setdefault((option, i), []).append((time.perf_counter() - start) * 1000)
        if n % 500 == 0:
            print(f"  {n} of {len(plan)}", flush=True)

    found = summarise(samples, OPTIONS, args.repeats)
    found["messages"] = len(texts)
    found["longest_message_characters"] = len(longest)
    (OUT / "detector_timing.json").write_text(json.dumps(found, indent=2, sort_keys=True) + "\n",
                                              encoding="utf-8")
    print(f"\n{len(texts)} dev messages, {args.repeats} repeats, options interleaved per message, "
          f"device {args.device}")
    for option in OPTIONS:
        mine = found[option]
        print(f"  option {option}: p50 {mine['p50']} ms, p95 {mine['p95']} ms   "
              f"(per repeat p50 {mine['p50_per_repeat']}, p95 {mine['p95_per_repeat']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())


def cpu_main(argv: list[str] | None = None) -> int:
    """Time one model on CPU, which is where the live API actually runs.

        python -c "from tools.timing import cpu_main; cpu_main()" -- MODEL

    Same method as the GPU run: warm up on the longest message first, then three repeats, and report
    the median repeat rather than the best. There is nothing to interleave -- one model, one path --
    so the fairness this protects is only against a cold cache and a lucky repeat.
    """
    import argparse
    import statistics
    import time

    from dl import deberta

    parser = argparse.ArgumentParser(description=cpu_main.__doc__)
    parser.add_argument("model")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args(argv)

    texts = [json.loads(line)["text"] for line in open(OUT / "dev.jsonl", encoding="utf-8")]
    model = deberta.load(DATA / "dl" / "models" / args.model, device="cpu")
    longest = max(texts, key=len)
    for _ in range(3):
        model.score([longest, "warm up the kernels"])

    per_repeat = []
    for repeat in range(args.repeats):
        taken = []
        for text in texts:
            started = time.perf_counter()
            model.score([text])
            taken.append((time.perf_counter() - started) * 1000)
        taken.sort()
        per_repeat.append({"p50": taken[len(taken) // 2], "p95": taken[int(len(taken) * 0.95)]})
        print(f"  repeat {repeat}: p50 {per_repeat[-1]['p50']:.1f} ms, "
              f"p95 {per_repeat[-1]['p95']:.1f} ms", flush=True)

    out = {"model": args.model, "device": "cpu", "messages": len(texts),
           "repeats": args.repeats, "per_repeat": per_repeat,
           "p50": round(statistics.median(r["p50"] for r in per_repeat), 1),
           "p95": round(statistics.median(r["p95"] for r in per_repeat), 1)}
    print(f"{args.model} on CPU: p50 {out['p50']} ms, p95 {out['p95']} ms "
          f"over {len(texts)} messages")
    (DATA / "cleaning" / "cpu_timing.json").write_text(json.dumps(out, indent=1) + "\n",
                                                       encoding="utf-8")
    return 0
