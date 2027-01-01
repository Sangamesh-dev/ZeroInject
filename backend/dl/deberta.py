"""
Fine-tune microsoft/deberta-v3-small, MIT licence, at a pinned revision.

The repository at that revision ships pytorch_model.bin and no safetensors file, so the
pretrained weights are read with weights-only loading. Everything saved here is safetensors
plus JSON. Scoring sweeps overlapping token windows over the whole message and keeps the
highest, so nothing is cut off. bf16 or fp32, never fp16.
"""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from sklearn.metrics import average_precision_score
from torch import nn

from dl import data
from dl.bilstm import pick_device, seed_everything

REPO = "microsoft/deberta-v3-small"
REVISION = "a36c739020e01763fe789b4b85e2df55d6180012"
LICENCE = "MIT"


class Detector:
    """One number from 0 (harmless) to 1 (attack) per message."""

    kind = "deberta"

    def __init__(self, tokenizer, net, settings: dict, device=None):
        self.tokenizer, self.settings = tokenizer, dict(settings)
        self.device = pick_device(device)
        self.net = net.to(self.device).eval()

    def ids(self, text: str) -> list[int]:
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def pieces(self, text: str) -> list[list[int]]:
        """Token windows, each wrapped in the model's own start and end tokens."""
        ids = self.ids(text)
        room = self.settings["window"] - 2
        return [[self.tokenizer.cls_token_id] + ids[start:end] + [self.tokenizer.sep_token_id]
                for start, end in data.spans(len(ids), room, max(1, room // 2))]

    def batch(self, pieces: list[list[int]]) -> np.ndarray:
        if not pieces:
            return np.zeros(0)
        found = []
        self.net.eval()
        with torch.no_grad():
            for start in range(0, len(pieces), 32):
                ids, mask = self.tensors(pieces[start:start + 32])
                logits = self.net(input_ids=ids, attention_mask=mask).logits.squeeze(-1).float()
                found.append(torch.sigmoid(logits).cpu().numpy().reshape(-1))
        return np.concatenate(found)

    def tensors(self, rows: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
        width = max(len(r) for r in rows)
        pad = self.tokenizer.pad_token_id or 0
        ids = torch.full((len(rows), width), pad, dtype=torch.long)
        mask = torch.zeros((len(rows), width), dtype=torch.long)
        for i, row in enumerate(rows):
            ids[i, :len(row)] = torch.tensor(row, dtype=torch.long)
            mask[i, :len(row)] = 1
        return ids.to(self.device), mask.to(self.device)

    def score(self, texts: list[str]) -> list[float]:
        pieces, belongs = [], []
        for i, text in enumerate(texts):
            for piece in self.pieces(text):
                pieces.append(piece)
                belongs.append(i)
        found = [0.0] * len(texts)
        for i, score in zip(belongs, data.checked(self.batch(pieces), len(pieces))):  # BYP-011
            found[i] = max(found[i], score)
        return found

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        save_file({k: v.cpu().contiguous() for k, v in self.net.state_dict().items()},
                  str(path.with_suffix(".safetensors")))
        # The tokenizer travels with the weights, so scoring needs neither the cache nor the network.
        folder = tokenizer_folder(path)
        self.tokenizer.save_pretrained(str(folder))
        hashes = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(folder.iterdir()) if f.is_file()}
        path.with_suffix(".json").write_text(json.dumps(
            {"kind": self.kind, "settings": self.settings, "repo": REPO, "revision": REVISION,
             "licence": LICENCE, "tokenizer": hashes, "config": self.net.config.to_dict()},
            ensure_ascii=False, default=str), "utf-8")


def pretrained(settings: dict, seed: int, device=None) -> Detector:
    """Weights from the pinned revision, read with weights-only loading."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    seed_everything(seed)
    tokenizer = AutoTokenizer.from_pretrained(REPO, revision=REVISION)
    # dtype=float32 is not optional: this repository's config.json asks for float16 and transformers
    # honours it, which the plan forbids. In fp16 Adam turns the weights to NaN within a few steps.
    net = AutoModelForSequenceClassification.from_pretrained(REPO, revision=REVISION, num_labels=1,
                                                             dtype=torch.float32)
    if any(p.dtype is not torch.float32 for p in net.parameters()):
        raise ValueError("the pretrained weights did not load as float32")
    return Detector(tokenizer, net, settings, device)


def tokenizer_folder(path: Path) -> Path:
    """The tokenizer files sit beside the weights, under <name>-tokenizer."""
    path = Path(path)
    return path.with_name(path.stem + "-tokenizer")


def local_tokenizer(path: Path, hashes: dict):
    """Read the saved tokenizer, checking every file against the hash written with it."""
    from transformers import DebertaV2Tokenizer

    folder = tokenizer_folder(path)
    if not hashes or not folder.is_dir():
        raise FileNotFoundError(f"no tokenizer was saved beside {Path(path).name}; re-save the model")
    for name, want in sorted(hashes.items()):
        here = folder / name
        if not here.is_file():
            raise ValueError(f"the saved tokenizer is missing {name}")
        if hashlib.sha256(here.read_bytes()).hexdigest() != want:
            raise ValueError(f"the saved tokenizer file {name} does not match the hash saved with it")
    return DebertaV2Tokenizer.from_pretrained(str(folder), local_files_only=True)


def load(path: Path, tokenizer=None, device=None) -> Detector:
    from transformers import DebertaV2Config, DebertaV2ForSequenceClassification

    path = Path(path)
    saved = json.loads(path.with_suffix(".json").read_text("utf-8"))
    net = DebertaV2ForSequenceClassification(DebertaV2Config(**{**saved["config"], "dtype": "float32"}))
    net.load_state_dict(load_file(str(path.with_suffix(".safetensors"))))
    if tokenizer is None:
        tokenizer = local_tokenizer(path, saved.get("tokenizer", {}))
    return Detector(tokenizer, net, saved["settings"], device)


def fit(train: list[dict], dev: list[dict], settings: dict, seed: int,
        weights: list[float] | None = None, device=None, minutes: float = 40.0) -> tuple[Detector, dict]:
    """Train on the first token window of every row. Stops early on dev average precision."""
    started = time.perf_counter()
    model = pretrained(settings, seed, device)
    if model.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    rows = [model.pieces(r["text"])[0] for r in train]
    labels = torch.tensor([float(r["label"]) for r in train], device=model.device)
    weight = torch.tensor([float(w) for w in (weights or [1.0] * len(train))], device=model.device)
    share = sum(r["label"] for r in train) / max(1, len(train))
    positive = torch.tensor((1 - share) / max(share, 1e-6) if settings.get("balance") else 1.0, device=model.device)
    loss_fn = nn.BCEWithLogitsLoss(reduction="none", pos_weight=positive)
    optimizer = torch.optim.AdamW(model.net.parameters(), lr=settings["lr"], weight_decay=0.01)
    batch_size, accumulate = settings["batch"], settings.get("accumulate", 1)
    steps = max(1, (len(rows) + batch_size - 1) // batch_size // accumulate) * settings["epochs"]
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=settings["lr"], total_steps=steps,
                                                   pct_start=0.06, anneal_strategy="linear")
    bf16 = model.device.type == "cuda" and torch.cuda.is_bf16_supported()
    dev_labels = [r["label"] for r in dev]
    best, best_state, ran, stopped = -1.0, None, 0, None

    for epoch in range(settings["epochs"]):
        model.net.train()
        order = np.random.RandomState(seed + epoch).permutation(len(rows))
        optimizer.zero_grad(set_to_none=True)
        for step, start in enumerate(range(0, len(order), batch_size)):
            batch = order[start:start + batch_size]
            ids, mask = model.tensors([rows[i] for i in batch])
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                logits = model.net(input_ids=ids, attention_mask=mask).logits.squeeze(-1)
                losses = loss_fn(logits.float(), labels[batch])
                loss = (losses * weight[batch]).sum() / weight[batch].sum() / accumulate
            loss.backward()
            if (step + 1) % accumulate == 0:
                nn.utils.clip_grad_norm_(model.net.parameters(), 1.0)
                optimizer.step()
                if schedule.last_epoch < steps - 1:
                    schedule.step()
                optimizer.zero_grad(set_to_none=True)
            if (time.perf_counter() - started) / 60 > minutes:
                stopped = f"out of time after {minutes} minutes"
                break
        ran = epoch + 1
        found = average_precision_score(dev_labels, model.score([r["text"] for r in dev]))
        if found > best:
            best = found
            best_state = {k: v.detach().clone() for k, v in model.net.state_dict().items()}
        if stopped:
            break
    if best_state is not None:
        model.net.load_state_dict(best_state)
    model.net.eval()
    return model, {"dev_average_precision": float(best), "epochs_run": ran, "stopped": stopped,
                   "seconds": round(time.perf_counter() - started, 1),
                   "parameters": sum(p.numel() for p in model.net.parameters()),
                   "peak_gpu_mib": round(torch.cuda.max_memory_allocated() / 2 ** 20, 1) if bf16 else None}
