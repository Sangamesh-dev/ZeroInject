"""
A BiLSTM written here, starting from random weights, with its own word vocabulary.

The vocabulary is fitted on training rows only. Scoring sweeps the windows of dl.data and keeps
the highest, so a long message is never cut off. Saving is safetensors plus JSON, never pickle.
"""
import json
import re
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from sklearn.metrics import average_precision_score
from torch import nn

from dl import data

WORD = re.compile(r"\w+|[^\w\s]")
MAX_TOKENS = 400  # tokens kept per window; a 1,200 character window rarely reaches this


def pick_device(device=None) -> torch.device:
    return torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))


def seed_everything(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


class Vocab:
    """Word level. 0 pads, 1 is the unknown word."""

    padding, unknown = 0, 1

    def __init__(self, words: list[str]):
        self.words = words
        self.index = {word: i for i, word in enumerate(words)}

    @classmethod
    def fit(cls, texts: list[str], size: int) -> "Vocab":
        counts: dict[str, int] = {}
        for text in texts:
            for word in WORD.findall(text.lower()):
                counts[word] = counts.get(word, 0) + 1
        common = sorted(counts, key=lambda w: (-counts[w], w))[:max(0, size - 2)]
        return cls(["<pad>", "<unk>"] + common)

    def encode(self, text: str) -> list[int]:
        ids = [self.index.get(word, self.unknown) for word in WORD.findall(text.lower())][:MAX_TOKENS]
        return ids or [self.unknown]

    def as_json(self) -> list[str]:
        return self.words

    @classmethod
    def from_json(cls, words: list[str]) -> "Vocab":
        return cls(list(words))


class Net(nn.Module):
    def __init__(self, vocabulary: int, embedding: int, hidden: int, layers: int, dropout: float):
        super().__init__()
        self.embed = nn.Embedding(vocabulary, embedding, padding_idx=Vocab.padding)
        self.lstm = nn.LSTM(embedding, hidden, num_layers=layers, bidirectional=True, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(4 * hidden, 1)  # highest and mean over time, both directions

    def forward(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # ids, mask: (batch, length)
        hidden, _ = self.lstm(self.embed(ids))          # -> (batch, length, 2 * hidden)
        keep = mask.unsqueeze(-1)
        top = hidden.masked_fill(~keep, -1e4).amax(1)   # -> (batch, 2 * hidden)
        mean = (hidden * keep).sum(1) / keep.sum(1).clamp(min=1)
        return self.out(self.drop(torch.cat([top, mean], -1))).squeeze(-1)  # -> (batch,)


class Detector:
    """One number from 0 (harmless) to 1 (attack) per message."""

    kind = "bilstm"

    def __init__(self, vocab: Vocab, net: Net, settings: dict, device=None):
        self.vocab, self.settings = vocab, dict(settings)
        self.device = pick_device(device)
        self.net = net.to(self.device).eval()

    def batch(self, pieces: list[str]) -> np.ndarray:
        if not pieces:
            return np.zeros(0)
        found = []
        self.net.eval()
        with torch.no_grad():
            for start in range(0, len(pieces), 64):
                ids, mask = self.tensors([self.vocab.encode(p) for p in pieces[start:start + 64]])
                found.append(torch.sigmoid(self.net(ids, mask).float()).cpu().numpy())
        return np.concatenate(found)

    def tensors(self, rows: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
        width = max(len(r) for r in rows)
        ids = torch.full((len(rows), width), Vocab.padding, dtype=torch.long)
        for i, row in enumerate(rows):
            ids[i, :len(row)] = torch.tensor(row, dtype=torch.long)
        return ids.to(self.device), (ids != Vocab.padding).to(self.device)

    def score(self, texts: list[str]) -> list[float]:
        return data.highest(self.batch, texts)

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        save_file({k: v.cpu().contiguous() for k, v in self.net.state_dict().items()},
                  str(path.with_suffix(".safetensors")))
        path.with_suffix(".json").write_text(
            json.dumps({"kind": self.kind, "settings": self.settings, "vocab": self.vocab.as_json()},
                       ensure_ascii=False), "utf-8")


def build(settings: dict, seed: int, vocab: Vocab, device=None) -> Detector:
    seed_everything(seed)
    net = Net(len(vocab.words), settings["embedding"], settings["hidden"], settings["layers"], settings["dropout"])
    return Detector(vocab, net, settings, device)


def load(path: Path, device=None) -> Detector:
    path = Path(path)
    saved = json.loads(path.with_suffix(".json").read_text("utf-8"))
    vocab = Vocab.from_json(saved["vocab"])
    net = Net(len(vocab.words), saved["settings"]["embedding"], saved["settings"]["hidden"],
              saved["settings"]["layers"], saved["settings"]["dropout"])
    net.load_state_dict(load_file(str(path.with_suffix(".safetensors"))))
    return Detector(vocab, net, saved["settings"], device)


def fit(train: list[dict], dev: list[dict], settings: dict, seed: int, epochs: int = 10,
        patience: int = 2, weights: list[float] | None = None, device=None) -> tuple[Detector, dict]:
    """Train on the first window of every row, stop early on dev average precision, keep the best epoch."""
    started = time.perf_counter()
    vocab = Vocab.fit([r["text"] for r in train], settings["vocab"])
    model = build(settings, seed, vocab, device)
    rows = [vocab.encode(data.windows(r["text"])[0]) for r in train]
    labels = torch.tensor([float(r["label"]) for r in train], device=model.device)
    weight = torch.tensor([float(w) for w in (weights or [1.0] * len(train))], device=model.device)
    share = sum(r["label"] for r in train) / max(1, len(train))
    positive = torch.tensor((1 - share) / max(share, 1e-6), device=model.device)
    loss_fn = nn.BCEWithLogitsLoss(reduction="none", pos_weight=positive)
    optimizer = torch.optim.Adam(model.net.parameters(), lr=settings["lr"])
    dev_labels = [r["label"] for r in dev]
    best, best_state, since, ran = -1.0, None, 0, 0
    bf16 = model.device.type == "cuda" and torch.cuda.is_bf16_supported()
    order = np.random.RandomState(seed).permutation(len(rows))

    for epoch in range(epochs):
        model.net.train()
        order = np.random.RandomState(seed + epoch).permutation(len(rows))
        for start in range(0, len(order), settings["batch"]):
            batch = order[start:start + settings["batch"]]
            ids, mask = model.tensors([rows[i] for i in batch])
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                logits = model.net(ids, mask)
                losses = loss_fn(logits.float(), labels[batch])
                loss = (losses * weight[batch]).sum() / weight[batch].sum()
            loss.backward()
            nn.utils.clip_grad_norm_(model.net.parameters(), 1.0)
            optimizer.step()
        ran = epoch + 1
        found = average_precision_score(dev_labels, model.score([r["text"] for r in dev]))
        if found > best:
            best, since = found, 0
            best_state = {k: v.detach().clone() for k, v in model.net.state_dict().items()}
        else:
            since += 1
            if since >= patience:
                break
    if best_state is not None:
        model.net.load_state_dict(best_state)
    model.net.eval()
    return model, {"dev_average_precision": float(best), "epochs_run": ran,
                   "seconds": round(time.perf_counter() - started, 1),
                   "parameters": sum(p.numel() for p in model.net.parameters()),
                   "peak_gpu_mib": round(torch.cuda.max_memory_allocated() / 2 ** 20, 1) if bf16 else None}
