"""
Compare the saved models on the same validation rows:  python -m dl.compare

Thresholds follow part 1: the review threshold is the lowest where the averaged false positive
rate and the shop rate are both under 1%. Nothing here trains on validation, and the final sets
stay locked. Writes data/dl/results.json.
"""
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from dl import data
from dl.run import DATA, OUT, SEED, run_baseline, splits
from eval.data import load_split
from eval.metrics import (SHOP_SOURCES, MIN_ATTACK, MIN_NORMAL, actions, at_most_0_1_percent,
                          choose_average_threshold, rate, source_average, under_1_percent)

EXTRACTION = {"prompt_extraction", "system_extraction", "prompt_leak"}
SYNTHETIC = {"wambosec"}  # written by a language model, per the source's own card
LENGTHS = ((0, 200), (200, 1000), (1000, 4000), (4000, 10 ** 9))
ROUNDS = 10_000


def load_detector(entry: dict):
    path = DATA / entry["model"]
    if entry["kind"] == "tfidf":
        from dl import baseline
        return baseline.load(path)
    if entry["kind"] == "bilstm":
        from dl import bilstm
        return bilstm.load(path)
    from dl import deberta
    return deberta.load(path)


def averaged_detection(rows: list[dict], flags: list[bool]) -> float | None:
    return source_average(rows, flags, 1)["average"]


def paired(rows: list[dict], flags_a: list[bool], flags_b: list[bool], seed: int, rounds: int = ROUNDS) -> dict:
    """Averaged detection of b minus a, resampling whole groups inside each source that counts."""
    sources = [s for s in sorted({r["source"] for r in rows if r["label"]})
               if sum(r["label"] and r["source"] == s for r in rows) >= MIN_ATTACK]
    per_source = []
    for source in sources:
        totals = defaultdict(lambda: [0, 0, 0])
        for r, a, b in zip(rows, flags_a, flags_b):
            if r["label"] and r["source"] == source:
                totals[r["group_id"]][0] += int(a)
                totals[r["group_id"]][1] += int(b)
                totals[r["group_id"]][2] += 1
        per_source.append(np.array(list(totals.values()), dtype=float))
    rng = np.random.default_rng(seed)
    draws = np.zeros(rounds)
    for table in per_source:
        picks = rng.integers(len(table), size=(rounds, len(table)))
        taken = table[picks]
        draws += (taken[:, :, 1].sum(1) - taken[:, :, 0].sum(1)) / taken[:, :, 2].sum(1)
    draws /= len(per_source)
    here = sum((t[:, 1].sum() - t[:, 0].sum()) / t[:, 2].sum() for t in per_source) / len(per_source)
    low, high = np.percentile(draws, [2.5, 97.5])
    return {"diff": float(here), "low": float(low), "high": float(high), "sources": sources}


def by_length(rows: list[dict], flags: list[bool]) -> dict:
    found = {}
    for low, high in LENGTHS:
        keep = [(r, f) for r, f in zip(rows, flags) if not r["label"] and low <= len(r["text"]) < high]
        name = f"{low}-{high}" if high < 10 ** 9 else f"{low}+"
        found[name] = rate([r for r, _ in keep], [f for _, f in keep]) if keep else None
    return found


def extraction(rows: list[dict], flags: list[bool]) -> dict:
    found = {}
    for name, keep in (("real", lambda r: r["source"] not in SYNTHETIC), ("synthetic", lambda r: r["source"] in SYNTHETIC)):
        picked = [(r, f) for r, f in zip(rows, flags) if r["label"] and r["family"] in EXTRACTION and keep(r)]
        found[name] = rate([r for r, _ in picked], [f for _, f in picked]) if picked else None
    return found


def report(rows: list[dict], scores, hard: list[dict], hard_scores) -> dict:
    review = choose_average_threshold(rows, scores, under_1_percent)
    block = choose_average_threshold(rows, scores, at_most_0_1_percent)
    taken = actions(scores, review if review is not None else np.inf, block if block is not None else np.inf)
    flags = [a != "ALLOW" for a in taken]
    blocked = [a == "BLOCK" for a in taken]
    shop = [(r, f) for r, f in zip(rows, flags) if not r["label"] and r["source"] in SHOP_SOURCES]
    return {
        "thresholds": {"review": review, "block": block},
        "averaged": {"detection": source_average(rows, flags, 1), "false_positive": source_average(rows, flags, 0)},
        "rows": {"detection": rate([r for r in rows if r["label"]], [f for r, f in zip(rows, flags) if r["label"]]),
                 "false_positive": rate([r for r in rows if not r["label"]],
                                        [f for r, f in zip(rows, flags) if not r["label"]])},
        "block_only": rate([r for r in rows if r["label"]], [f for r, f in zip(rows, blocked) if r["label"]]),
        "shop": rate([r for r, _ in shop], [f for _, f in shop]),
        "hard_normal": rate(hard, [s >= (review if review is not None else np.inf) for s in hard_scores]),
        "extraction": extraction(rows, flags),
        "false_positives_by_length": by_length(rows, flags),
        "flags": flags,
    }


def latency(detector, rows: list[dict]) -> dict:
    """On the CPU, one message at a time, as the API would."""
    if hasattr(detector, "device"):
        import torch

        detector.net.to(torch.device("cpu"))
        detector.device = torch.device("cpu")
    short = [r["text"] for r in rows if len(r["text"]) < 200][:30]
    filler = " ".join(r["text"] for r in rows if not r["label"])
    long = [(filler * 3)[i * 10_000:(i + 1) * 10_000] for i in range(10)]
    found = {}
    for name, texts in (("short", short), ("10k", long)):
        taken = []
        for text in texts:
            start = time.perf_counter()
            detector.score([text])
            taken.append((time.perf_counter() - start) * 1000)
        found[name] = {"p50": round(statistics.median(taken), 1),
                       "p95": round(sorted(taken)[max(0, int(len(taken) * 0.95) - 1)], 1), "n": len(taken)}
    return found


def size_on_disk(entry: dict) -> float:
    path = DATA / entry["model"]
    return round(sum((path.with_suffix(s)).stat().st_size for s in (".safetensors", ".json")) / 2 ** 20, 1)


def leave_one_source_out(kind: str, settings: dict, train: list[dict], dev: list[dict],
                         rows: list[dict]) -> dict:
    """
    Hold out a whole origin, then score only its validation rows. One seed.

    Two things this gets right that the first version did not. The threshold comes from this
    model's own scores on the sources it kept, as part 1 does, not from the full model's threshold:
    a threshold belongs to the scores it was chosen on. And sources that share an origin go out
    together, so jackhhao's attacks cannot stay in training as in-the-wild copies.
    """
    found = {}
    for group in data.origin_groups(train):
        name = " and ".join(group)
        kept = [r for r in train if r["source"] not in group]
        if kind == "tfidf":
            model, _ = run_baseline(kept, [r for r in dev if r["source"] not in group], settings, 0)
        else:
            from dl import deberta
            model, _ = deberta.fit(kept, [r for r in dev if r["source"] not in group], settings, seed=0)
        others = [r for r in rows if r["source"] not in group]
        review = choose_average_threshold(others, model.score([r["text"] for r in others]), under_1_percent)
        here = [r for r in rows if r["source"] in group]
        scores = model.score([r["text"] for r in here])
        flags = [s >= (review if review is not None else np.inf) for s in scores]
        found[name] = {
            "left_out": list(group),
            "threshold": review,
            "detection": rate([r for r in here if r["label"]], [f for r, f in zip(here, flags) if r["label"]]),
            "false_positive": rate([r for r in here if not r["label"]],
                                   [f for r, f in zip(here, flags) if not r["label"]]),
        }
        print(f"  without {name}: threshold {review}"
              f" detection {found[name]['detection']['rate']} ({found[name]['detection']['n']} rows)"
              f" false positives {found[name]['false_positive']['rate']}"
              f" ({found[name]['false_positive']['n']} rows)", flush=True)
        del model
    return found


def run_record() -> None:
    """
    python -m dl.compare record — writes data/dl_results.json, which Git tracks.

    The weights themselves stay out of Git, so this holds their hashes, the settings that made
    them, the environment, and the results. It also proves, on the real saved models, that a
    reloaded model gives exactly the same scores and that every score is a float from 0 to 1.
    """
    import hashlib

    import torch
    import transformers

    from dl import deberta

    rows = load_split("validation", DATA)[:200]
    saved = json.loads((OUT / "results.json").read_text("utf-8"))
    entries = [r for r in json.loads((OUT / "runs.json").read_text("utf-8")) if r["model"]]
    models = {}
    for entry in entries:
        path = DATA / entry["model"]
        weights = path.with_suffix(".safetensors").read_bytes()
        detector = load_detector(entry)
        first = detector.score([r["text"] for r in rows])
        again = load_detector(entry).score([r["text"] for r in rows])
        models[entry["run"]] = {
            "kind": entry["kind"], "seed": entry["seed"], "settings": entry["settings"],
            "rows": entry["rows"], "extra": entry["extra"],
            "sha256": hashlib.sha256(weights).hexdigest(),
            "bytes": len(weights),
            "reload_gives_the_same_scores": first == again,
            "every_score_is_a_float_from_0_to_1": all(type(s) is float and 0.0 <= s <= 1.0 for s in first),
        }
        print(f"  {entry['run']}: reload identical {models[entry['run']]['reload_gives_the_same_scores']}, "
              f"scores in range {models[entry['run']]['every_score_is_a_float_from_0_to_1']}", flush=True)
        del detector
    bad = [run for run, m in models.items()
           if not (m["reload_gives_the_same_scores"] and m["every_score_is_a_float_from_0_to_1"])]
    if bad:
        raise ValueError(f"reloading changed the scores, or a score was out of range: {bad}")
    saved["models"] = models
    saved["environment"] = {
        "torch": torch.__version__, "transformers": transformers.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "deberta": {"repo": deberta.REPO, "revision": deberta.REVISION, "licence": deberta.LICENCE,
                    "loaded_as": "float32"},
    }
    (DATA / "dl_results.json").write_text(json.dumps(saved, indent=1), "utf-8")
    print(f"wrote {DATA / 'dl_results.json'}: {len(models)} models, all reload-identical")


def run_loso() -> None:
    """python -m dl.compare loso — adds leave-one-source-out to the results already written."""
    train, dev = splits()
    rows = load_split("validation", DATA)
    saved = json.loads((OUT / "results.json").read_text("utf-8"))
    entries = {r["run"]: r for r in json.loads((OUT / "runs.json").read_text("utf-8")) if r["model"]}
    found = {}
    for kind in ("tfidf", "deberta"):
        run = saved["median_seed"][kind]
        print(f"leave-one-source-out for {kind} ({run})", flush=True)
        found[kind] = leave_one_source_out(kind, entries[run]["settings"], train, dev, rows)
    saved["leave_one_source_out"] = found
    (OUT / "results.json").write_text(json.dumps(saved, indent=1), "utf-8")


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "loso":
        return run_loso()
    if len(sys.argv) > 1 and sys.argv[1] == "record":
        return run_record()
    train, dev = splits()
    rows = load_split("validation", DATA)
    hard = load_split("hard_normal", DATA)
    texts, hard_texts = [r["text"] for r in rows], [r["text"] for r in hard]
    entries = [r for r in json.loads((OUT / "runs.json").read_text("utf-8")) if r["model"]]
    results, scored = {}, {}

    for entry in entries:
        detector = load_detector(entry)
        print(f"scoring {entry['run']} on {len(rows)} validation rows", flush=True)
        scores = detector.score(texts)
        found = report(rows, scores, hard, detector.score(hard_texts))
        found["size_mib"] = size_on_disk(entry)
        found["peak_gpu_mib"] = entry["history"].get("peak_gpu_mib")
        found["dev_average_precision"] = entry["history"]["dev_average_precision"]
        found["seconds_to_train"] = entry["history"]["seconds"]
        found["latency_ms"] = latency(detector, rows)
        results[entry["run"]] = found
        scored[entry["run"]] = scores
        print(f"  averaged detection {found['averaged']['detection']['average']}"
              f"  false positives {found['averaged']['false_positive']['average']}", flush=True)
        del detector

    # the median seed of each model, never the best
    medians = {}
    for kind in ("tfidf", "bilstm", "deberta"):
        seeds = [e["run"] for e in entries if e["kind"] == kind and not e["extra"]]
        if seeds:
            order = sorted(seeds, key=lambda run: results[run]["averaged"]["detection"]["average"])
            medians[kind] = order[len(order) // 2]

    paired_against_baseline = {}
    if "tfidf" in medians:
        base = results[medians["tfidf"]]["flags"]
        for kind, run in medians.items():
            if kind != "tfidf":
                paired_against_baseline[kind] = paired(rows, base, results[run]["flags"], SEED)

    for found in results.values():
        found.pop("flags")

    out = {
        "seed": SEED,
        "validation_rows": len(rows),
        "median_seed": medians,
        "per_run": results,
        "seed_spread": {kind: {
            "runs": [e["run"] for e in entries if e["kind"] == kind and not e["extra"]],
            "averaged_detection": [results[e["run"]]["averaged"]["detection"]["average"]
                                   for e in entries if e["kind"] == kind and not e["extra"]],
        } for kind in ("tfidf", "bilstm", "deberta") if any(e["kind"] == kind and not e["extra"] for e in entries)},
        "paired_against_baseline": paired_against_baseline,
    }
    (OUT / "results.json").write_text(json.dumps(out, indent=1), "utf-8")
    print(json.dumps({"median_seed": medians, "paired": paired_against_baseline}, indent=1))


if __name__ == "__main__":
    main()
