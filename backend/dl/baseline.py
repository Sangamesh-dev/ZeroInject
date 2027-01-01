"""
The part 1 TF-IDF baseline, retrained on the same rows as the deep models, so the comparison is fair.

Same vectorizer settings and same logistic regression as ml/baseline.py. What this adds: row
weights for the extra attacks, window scoring, and saving as safetensors plus JSON.
"""
import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
from safetensors.torch import load_file, save_file
from sklearn.linear_model import LogisticRegression

from dl import data
from ml.baseline import SETTINGS, Baseline, vectorizer


class Detector:
    """One number from 0 (harmless) to 1 (attack) per message, over windows."""

    kind = "tfidf"

    def __init__(self, model: Baseline):
        self.model = model

    def batch(self, pieces: list[str]) -> np.ndarray:
        return self.model.score(pieces) if pieces else np.zeros(0)

    def score(self, texts: list[str]) -> list[float]:
        return data.highest(self.batch, texts)

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {"weights": torch.tensor(np.asarray(self.model.weights, dtype=np.float64)),
                  "bias": torch.tensor(np.asarray(self.model.bias, dtype=np.float64))}
        for kind, v in self.model.vectorizers.items():
            arrays[f"idf_{kind}"] = torch.tensor(np.asarray(v.idf_, dtype=np.float64))
        save_file(arrays, str(path.with_suffix(".safetensors")))
        words = {kind: v.get_feature_names_out().tolist() for kind, v in self.model.vectorizers.items()}
        path.with_suffix(".json").write_text(json.dumps({"kind": self.kind, "vocab": words}, ensure_ascii=False),
                                             "utf-8")


def fit(rows: list[dict], seed: int, weights: list[float] | None = None) -> Detector:
    """The vocabulary and the weights come from these rows only."""
    texts, labels = [r["text"] for r in rows], [r["label"] for r in rows]
    vectorizers = {kind: vectorizer(kind) for kind in SETTINGS}
    features = sp.hstack([v.fit_transform(texts) for v in vectorizers.values()], format="csr")
    model = LogisticRegression(solver="liblinear", class_weight="balanced", random_state=seed)
    model.fit(features, labels, sample_weight=weights)
    return Detector(Baseline(vectorizers, model.coef_[0], model.intercept_))


def load(path: Path) -> Detector:
    path = Path(path)
    saved = json.loads(path.with_suffix(".json").read_text("utf-8"))
    arrays = load_file(str(path.with_suffix(".safetensors")))
    vectorizers = {}
    for kind in SETTINGS:
        vectorizers[kind] = vectorizer(kind, vocabulary=saved["vocab"][kind])
        vectorizers[kind].idf_ = arrays[f"idf_{kind}"].numpy()
    return Detector(Baseline(vectorizers, arrays["weights"].numpy(), arrays["bias"].numpy()))
