"""Baseline: TF-IDF word and character n-grams with logistic regression. Not connected to the API."""
import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

SETTINGS = {
    "word": {"analyzer": "word", "ngram_range": (1, 2), "token_pattern": r"(?u)\b\w+\b", "max_features": 50_000},
    "char": {"analyzer": "char_wb", "ngram_range": (3, 5), "max_features": 100_000},
}


def vectorizer(kind: str, **extra) -> TfidfVectorizer:
    return TfidfVectorizer(lowercase=True, sublinear_tf=True, min_df=2, **{**SETTINGS[kind], **extra})


class Baseline:
    def __init__(self, vectorizers: dict, weights: np.ndarray, bias: np.ndarray):
        self.vectorizers, self.weights, self.bias = vectorizers, weights, bias

    def score(self, texts: list[str]) -> np.ndarray:
        """One number from 0 (harmless) to 1 (attack) per text."""
        features = sp.hstack([v.transform(texts) for v in self.vectorizers.values()], format="csr")
        return expit(features @ self.weights + self.bias[0])

    def feature_names(self) -> list[str]:
        return [f"{kind}: {name}" for kind, v in self.vectorizers.items() for name in v.get_feature_names_out()]


def train(rows: list[dict], seed: int) -> Baseline:
    """The vocabulary and the weights come from these rows only. Settings are fixed in advance, not tuned."""
    texts, labels = [r["text"] for r in rows], [r["label"] for r in rows]
    vectorizers = {kind: vectorizer(kind) for kind in SETTINGS}
    features = sp.hstack([v.fit_transform(texts) for v in vectorizers.values()], format="csr")
    model = LogisticRegression(solver="liblinear", class_weight="balanced", random_state=seed).fit(features, labels)
    return Baseline(vectorizers, model.coef_[0], model.intercept_)


def save(model: Baseline, path: Path) -> None:
    """JSON for the vocabulary and plain number arrays for the weights. A pickle could run code when it is loaded."""
    path.parent.mkdir(parents=True, exist_ok=True)
    words = {kind: v.get_feature_names_out().tolist() for kind, v in model.vectorizers.items()}
    path.with_suffix(".json").write_text(json.dumps(words, ensure_ascii=False), "utf-8")
    np.savez(path.with_suffix(".npz"), weights=model.weights, bias=model.bias,
             **{f"idf_{kind}": v.idf_ for kind, v in model.vectorizers.items()})


def load(path: Path) -> Baseline:
    words = json.loads(path.with_suffix(".json").read_text("utf-8"))
    vectorizers = {}
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as arrays:
        for kind in SETTINGS:
            vectorizers[kind] = vectorizer(kind, vocabulary=words[kind])
            vectorizers[kind].idf_ = arrays[f"idf_{kind}"]
        return Baseline(vectorizers, arrays["weights"], arrays["bias"])
