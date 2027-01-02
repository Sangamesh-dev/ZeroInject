"""
Retrain the detector on wrapped and split attacks. Candidates only: nothing here goes live.

    python -m tools.retrain amounts     # 20% and 40% new rows, seed 0, choose on the wrapped dev
    python -m tools.retrain seeds       # three seeds of the winner

Writes candidate weights to data/dl/models/retrain-* and its own record to data/retrain_results.json.
config.DETECTOR_RUN, data/dl_results.json and the live weights are untouched, so the API keeps
serving deberta-2-seed0 whatever this produces. Promotion is a later step and only for a model that
passed the limits in docs/retrain-plan.md.
"""
import argparse
import json
import statistics
import sys
import time

from config import DATA
from dl import data as dl_data
from dl.run import MODELS, best
from eval.data import load_split
from tools.wrapped_sets import SEED, take

RESULTS = DATA / "retrain_results.json"
AMOUNTS = (0.2, 0.4)
SEEDS = (0, 1, 2)


def wrapped_rows(name: str) -> list[dict]:
    path = DATA / "splits" / f"{name}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def results() -> list[dict]:
    return json.loads(RESULTS.read_text(encoding="utf-8")) if RESULTS.exists() else []


def record(entry: dict) -> None:
    RESULTS.write_text(json.dumps(results() + [entry], indent=1, sort_keys=True) + "\n",
                       encoding="utf-8")


def training_rows(fraction: float) -> tuple[list[dict], list[dict], int, list[float]]:
    """(rows to train on, wrapped dev rows, how many new rows were added, per-row weights).

    train_a_extra comes in unwrapped at week 3's weighting (dl.data.weights): the retrain lost ground
    on plain attacks, and these are plain attacks the model has never been trained on.
    """
    train, dev = dl_data.dev_split(load_split("train_a", DATA), 0.1, SEED)
    extra = take(wrapped_rows("train_a_wrapped"), fraction, base=len(train))
    plain = load_split("train_a_extra", DATA)
    rows = train + extra + plain
    weights = dl_data.weights(rows, {r["id"] for r in plain})
    return rows, dev + wrapped_rows("train_a_wrapped_dev"), len(extra), weights


def winner(entries: list[dict]) -> dict:
    """The amount with the higher average precision on the wrapped dev split. Seed 0 only."""
    mine = [e for e in entries if e["stage"] == "amounts"]
    if not mine:
        sys.exit("run: python -m tools.retrain amounts")
    return max(mine, key=lambda e: e["history"]["dev_average_precision"])


def median_of(entries: list[dict], key: str) -> float:
    return statistics.median(e["history"][key] for e in entries)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["amounts", "seeds", "round2"])
    args = parser.parse_args(argv)

    from dl import deberta

    settings = best("deberta")
    print(f"current best setting: {settings['name']} {settings}", flush=True)

    if args.stage == "amounts":
        for fraction in AMOUNTS:
            rows, dev, added, weights = training_rows(fraction)
            share = sum(r["label"] for r in rows) / len(rows)
            print(f"\n{fraction:.0%}: {len(rows)} rows ({added} new, {share:.1%} attacks), "
                  f"dev {len(dev)}", flush=True)
            started = time.perf_counter()
            model, history = deberta.fit(rows, dev, settings, seed=0, weights=weights)
            name = f"retrain-{int(fraction * 100)}-seed0"
            model.save(MODELS / name)
            record({"stage": "amounts", "run": name, "fraction": fraction, "added": added,
                    "rows": len(rows), "seed": 0, "settings": settings, "history": history,
                    "minutes": round((time.perf_counter() - started) / 60, 1),
                    "model": f"dl/models/{name}"})
            print(f"  dev average precision {history['dev_average_precision']:.4f} "
                  f"in {history.get('epochs_run', '?')} epochs", flush=True)
            del model
        chosen = winner(results())
        print(f"\nwinner on the wrapped dev split: {chosen['fraction']:.0%} "
              f"({chosen['history']['dev_average_precision']:.4f})")
    elif args.stage == "round2":
        # Same setting and the same amount as round one's winner, three seeds, no sweep. The amount
        # is whatever the rebuilt file holds: the stricter cap leaves fewer rows than 40% would ask
        # for, and the count is reported as built rather than padded.
        for seed in SEEDS:
            rows, dev, added, weights = training_rows(0.4)
            share = sum(r["label"] for r in rows) / len(rows)
            print(f"\nseed {seed}: {len(rows)} rows ({added} wrapped, {share:.1%} attacks), "
                  f"dev {len(dev)}", flush=True)
            started = time.perf_counter()
            model, history = deberta.fit(rows, dev, settings, seed=seed, weights=weights)
            name = f"round2-seed{seed}"
            model.save(MODELS / name)
            record({"stage": "round2", "run": name, "fraction": 0.4, "added": added,
                    "rows": len(rows), "seed": seed, "settings": settings, "history": history,
                    "minutes": round((time.perf_counter() - started) / 60, 1),
                    "model": f"dl/models/{name}"})
            print(f"  dev average precision {history['dev_average_precision']:.4f}", flush=True)
            del model
        mine = [e for e in results() if e["stage"] == "round2"]
        print(f"\nthree seeds, median dev average precision "
              f"{median_of(mine, 'dev_average_precision'):.4f} "
              f"(all: {[round(e['history']['dev_average_precision'], 4) for e in mine]})")
    else:
        chosen = winner(results())
        print(f"winner: {chosen['fraction']:.0%} new rows ({chosen['added']} rows)", flush=True)
        for seed in SEEDS:
            if seed == 0:
                print(f"  seed 0 already trained as {chosen['run']}", flush=True)
                continue
            rows, dev, added, weights = training_rows(chosen["fraction"])
            started = time.perf_counter()
            model, history = deberta.fit(rows, dev, settings, seed=seed, weights=weights)
            name = f"retrain-{int(chosen['fraction'] * 100)}-seed{seed}"
            model.save(MODELS / name)
            record({"stage": "seeds", "run": name, "fraction": chosen["fraction"], "added": added,
                    "rows": len(rows), "seed": seed, "settings": settings, "history": history,
                    "minutes": round((time.perf_counter() - started) / 60, 1),
                    "model": f"dl/models/{name}"})
            print(f"  seed {seed}: dev average precision "
                  f"{history['dev_average_precision']:.4f}", flush=True)
            del model
        mine = [e for e in results() if e["fraction"] == chosen["fraction"]]
        print(f"\nthree seeds, median dev average precision "
              f"{median_of(mine, 'dev_average_precision'):.4f} "
              f"(all: {[round(e['history']['dev_average_precision'], 4) for e in mine]})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
