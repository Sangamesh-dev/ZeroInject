"""
Data for the deep learning runs: the dev split, window scoring and the weights for the extra attacks.

No torch here, so the checks in tests/test_dl_data.py run in either virtual environment.
"""
from ml.build import share
from ml.rules import origin  # noqa: F401  re-exported: the origin decides the 25% cap

EXTRA_WEIGHT = 0.3  # where a train_a_extra row starts before any scaling
LARGEST_SHARE = 0.25  # of the total attack weight, per origin
WINDOW, STRIDE = 1200, 600  # characters, for the baseline and the BiLSTM


def dev_split(rows: list[dict], fraction: float = 0.1, seed: int = 42) -> tuple[list[dict], list[dict]]:
    """Whole groups of near copies go to dev, so nothing in dev has a near copy in training."""
    groups = {}
    for r in rows:
        groups.setdefault(r["group_id"], []).append(r)
    wanted, taken, held = fraction * len(rows), 0, set()
    for name in sorted(groups, key=lambda g: share(seed, f"dev {g}")):
        if taken >= wanted:
            break
        held.add(name)
        taken += len(groups[name])
    return ([r for r in rows if r["group_id"] not in held],
            [r for r in rows if r["group_id"] in held])


def spans(n: int, size: int = WINDOW, stride: int = STRIDE) -> list[tuple[int, int]]:
    """Overlapping windows covering 0..n. The last one ends at n, so nothing is cut off."""
    if n <= size:
        return [(0, n)]
    starts = list(range(0, n - size + 1, stride))
    if starts[-1] != n - size:
        starts.append(n - size)
    return [(start, start + size) for start in starts]


def windows(text: str, size: int = WINDOW, stride: int = STRIDE) -> list[str]:
    """Any stretch of text as long as the stride sits whole inside at least one window."""
    return [text[start:end] for start, end in spans(len(text), size, stride)]


def highest(score_batch, texts: list[str], size: int = WINDOW, stride: int = STRIDE) -> list[float]:
    """Score every window of every message and keep the highest. Nothing is cut off, nothing is averaged away."""
    pieces, belongs = [], []
    for i, text in enumerate(texts):
        for piece in windows(text, size, stride):
            pieces.append(piece)
            belongs.append(i)
    found = [0.0] * len(texts)
    for i, score in zip(belongs, score_batch(pieces)):
        found[i] = max(found[i], float(score))
    return found


def weights(rows: list[dict], extra_ids: set, start: float = EXTRA_WEIGHT,
            cap: float = LARGEST_SHARE) -> list[float]:
    """
    Extra attacks come in at a lower weight. An origin over the cap is scaled down as a whole.

    Scaling the origin, not only its extra rows, is what makes the extra rows worth anything:
    train_a already sits at the cap for three origins, so the origin keeps the same share of the
    attack weight and only spreads it over more distinct rows.
    """
    weight = [start if r["id"] in extra_ids else 1.0 for r in rows]
    attacks = {}
    for i, r in enumerate(rows):
        if r["label"]:
            attacks.setdefault(origin(r), []).append(i)
    for _ in range(500):
        totals = {name: sum(weight[i] for i in idx) for name, idx in attacks.items()}
        total = sum(totals.values())
        if not totals or max(totals.values()) <= cap * total + 1e-9:
            return weight
        worst = max(totals, key=totals.get)
        # scale s where s * w / (total - w + s * w) == cap
        scale = cap * (total - totals[worst]) / ((1 - cap) * totals[worst])
        for i in attacks[worst]:
            weight[i] *= scale
    raise ValueError("the origin weights did not settle")
