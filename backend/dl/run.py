"""
Run the experiments in docs/experiment-plan.md, one stage at a time:

    python -m dl.run baseline          retrain the TF-IDF baseline on train minus dev, three seeds
    python -m dl.run bilstm-sweep      the five BiLSTM settings, judged on dev
    python -m dl.run bilstm-seeds      the best BiLSTM setting, three seeds
    python -m dl.run deberta-sweep     the five DeBERTa settings, judged on dev
    python -m dl.run deberta-seeds     the best DeBERTa setting, three seeds
    python -m dl.run extra             the best baseline and DeBERTa again, with train_a_extra

Every run appends to data/dl/runs.json. Models go to data/dl/models, which Git ignores.
Validation is never touched here: it is only for thresholds and the final comparison.
"""
import argparse
import json
import sys
import time
from pathlib import Path

from dl import data
from eval.data import load_split

SEED = 42
DATA = Path(__file__).resolve().parents[2] / "data"
OUT = DATA / "dl"
MODELS = OUT / "models"
SEEDS = (0, 1, 2)

BILSTM = [
    {"name": "bilstm-1", "vocab": 30_000, "embedding": 128, "hidden": 128, "layers": 1, "dropout": 0.2, "lr": 1e-3, "batch": 64},
    {"name": "bilstm-2", "vocab": 30_000, "embedding": 256, "hidden": 256, "layers": 1, "dropout": 0.3, "lr": 1e-3, "batch": 64},
    {"name": "bilstm-3", "vocab": 30_000, "embedding": 128, "hidden": 128, "layers": 2, "dropout": 0.3, "lr": 1e-3, "batch": 64},
    {"name": "bilstm-4", "vocab": 60_000, "embedding": 256, "hidden": 256, "layers": 1, "dropout": 0.3, "lr": 3e-4, "batch": 64},
    {"name": "bilstm-5", "vocab": 30_000, "embedding": 256, "hidden": 256, "layers": 1, "dropout": 0.5, "lr": 1e-3, "batch": 32},
]

DEBERTA = [
    {"name": "deberta-1", "lr": 2e-5, "epochs": 2, "window": 256, "batch": 16, "accumulate": 2},
    {"name": "deberta-2", "lr": 3e-5, "epochs": 2, "window": 256, "batch": 16, "accumulate": 2},
    {"name": "deberta-3", "lr": 1e-5, "epochs": 3, "window": 256, "batch": 16, "accumulate": 2},
    {"name": "deberta-4", "lr": 2e-5, "epochs": 2, "window": 384, "batch": 8, "accumulate": 4},
    {"name": "deberta-5", "lr": 2e-5, "epochs": 2, "window": 256, "batch": 16, "accumulate": 2, "balance": True},
]


def splits() -> tuple[list[dict], list[dict]]:
    train, dev = data.dev_split(load_split("train_a", DATA), 0.1, SEED)
    return train, dev


def runs() -> list[dict]:
    path = OUT / "runs.json"
    return json.loads(path.read_text("utf-8")) if path.exists() else []


def record(entry: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "runs.json").write_text(json.dumps(runs() + [entry], indent=1), "utf-8")
    print(f"  {entry['run']}: dev average precision {entry['history']['dev_average_precision']:.4f}"
          f"  {entry['history']['seconds']}s", flush=True)


def best(kind: str) -> dict:
    """The setting with the highest dev average precision. Seeds are judged later, never by their best."""
    sweep = [r for r in runs() if r["stage"] == f"{kind}-sweep"]
    if not sweep:
        sys.exit(f"run: python -m dl.run {kind}-sweep")
    return max(sweep, key=lambda r: r["history"]["dev_average_precision"])["settings"]


def keep(model, name: str) -> str:
    model.save(MODELS / name)
    return str((MODELS / name).relative_to(DATA))


def run_baseline(train, dev, settings, seed, weights=None):
    from dl import baseline
    from sklearn.metrics import average_precision_score

    started = time.perf_counter()
    model = baseline.fit(train, seed, weights)
    found = average_precision_score([r["label"] for r in dev], model.score([r["text"] for r in dev]))
    return model, {"dev_average_precision": float(found), "epochs_run": 1,
                   "seconds": round(time.perf_counter() - started, 1),
                   "parameters": int(model.model.weights.size), "peak_gpu_mib": None}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["baseline", "bilstm-sweep", "bilstm-seeds", "deberta-sweep",
                                          "deberta-seeds", "extra"])
    stage = parser.parse_args().stage
    train, dev = splits()
    print(f"{stage}: {len(train)} training rows ({sum(r['label'] for r in train)} attacks), {len(dev)} dev rows",
          flush=True)

    if stage == "baseline":
        for seed in SEEDS:
            model, history = run_baseline(train, dev, {"name": "tfidf"}, seed)
            record({"stage": "baseline", "run": f"tfidf-seed{seed}", "kind": "tfidf", "seed": seed,
                    "settings": {"name": "tfidf"}, "history": history, "model": keep(model, f"tfidf-seed{seed}"),
                    "rows": len(train), "extra": False})

    elif stage == "bilstm-sweep":
        from dl import bilstm

        for settings in BILSTM:
            model, history = bilstm.fit(train, dev, settings, seed=0)
            record({"stage": "bilstm-sweep", "run": settings["name"], "kind": "bilstm", "seed": 0,
                    "settings": settings, "history": history, "model": None, "rows": len(train), "extra": False})

    elif stage == "bilstm-seeds":
        from dl import bilstm

        settings = best("bilstm")
        print(f"  best setting: {settings['name']}", flush=True)
        for seed in SEEDS:
            model, history = bilstm.fit(train, dev, settings, seed=seed)
            record({"stage": "bilstm-seeds", "run": f"{settings['name']}-seed{seed}", "kind": "bilstm", "seed": seed,
                    "settings": settings, "history": history,
                    "model": keep(model, f"bilstm-seed{seed}"), "rows": len(train), "extra": False})

    elif stage == "deberta-sweep":
        from dl import deberta

        for settings in DEBERTA:
            model, history = deberta.fit(train, dev, settings, seed=0)
            record({"stage": "deberta-sweep", "run": settings["name"], "kind": "deberta", "seed": 0,
                    "settings": settings, "history": history, "model": None, "rows": len(train), "extra": False})
            del model

    elif stage == "deberta-seeds":
        from dl import deberta

        settings = best("deberta")
        print(f"  best setting: {settings['name']}", flush=True)
        for seed in SEEDS:
            model, history = deberta.fit(train, dev, settings, seed=seed)
            record({"stage": "deberta-seeds", "run": f"{settings['name']}-seed{seed}", "kind": "deberta", "seed": seed,
                    "settings": settings, "history": history,
                    "model": keep(model, f"deberta-seed{seed}"), "rows": len(train), "extra": False})
            del model

    elif stage == "extra":
        from dl import deberta

        extra = load_split("train_a_extra", DATA)
        rows = train + extra
        weights = data.weights(rows, {r["id"] for r in extra})
        print(f"  {len(extra)} extra attacks, total attack weight "
              f"{sum(w for r, w in zip(rows, weights) if r['label']):.1f}", flush=True)
        model, history = run_baseline(rows, dev, {"name": "tfidf"}, 0, weights)[0:2]
        record({"stage": "extra", "run": "tfidf-extra", "kind": "tfidf", "seed": 0, "settings": {"name": "tfidf"},
                "history": history, "model": keep(model, "tfidf-extra"), "rows": len(rows), "extra": True})
        settings = best("deberta")
        model, history = deberta.fit(rows, dev, settings, seed=0, weights=weights)
        record({"stage": "extra", "run": f"{settings['name']}-extra", "kind": "deberta", "seed": 0,
                "settings": settings, "history": history, "model": keep(model, "deberta-extra"),
                "rows": len(rows), "extra": True})


if __name__ == "__main__":
    main()
