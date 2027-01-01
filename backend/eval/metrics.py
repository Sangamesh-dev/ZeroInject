"""Metrics on top of the real policy. REVIEW and BLOCK both count as flagged, so REVIEW on a normal message is an error."""
import math
from collections import Counter, defaultdict
from fractions import Fraction

import numpy as np

from pipeline.detector import DetectorResult
from pipeline.policy import ACTIONS, decide

SHOP_SOURCES = ("bitext", "shop_handwritten")
MIN_NORMAL, MIN_ATTACK = 300, 100  # rows a source needs before it counts in an average


def wilson(k: float, n: int) -> tuple[float, float] | None:
    """95% interval for a rate. It stays honest when the rate is 0 or 1."""
    if n == 0:
        return None
    z, p = 1.959964, k / n
    middle, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (middle - half) / (1 + z * z / n)), min(1.0, (middle + half) / (1 + z * z / n))


def actions(scores, review: float, block: float) -> list[str]:
    return [decide(DetectorResult("ok", float(s), "eval"), review, block).action for s in scores]


def rate(rows: list[dict], flags: list[bool]) -> dict:
    """Share flagged, per row and per group. Copies are not independent, so trust the group interval when they differ."""
    groups = defaultdict(list)
    for r, flag in zip(rows, flags):
        groups[r["group_id"]].append(flag)
    n, k = len(rows), sum(flags)
    group_rate = sum(sum(g) / len(g) for g in groups.values()) / len(groups) if groups else None
    return {"n": n, "flagged": k, "rate": k / n if n else None, "interval": wilson(k, n), "groups": len(groups),
            "group_rate": group_rate, "group_interval": wilson(group_rate * len(groups), len(groups)) if groups else None}


def source_average(rows: list[dict], flags: list[bool], label: int) -> dict:
    """Every source counts the same, however many rows it has. Small sources are reported but left out."""
    parts = {}
    for source in sorted({r["source"] for r in rows if r["label"] == label}):
        parts[source] = rate(*_only(rows, flags, lambda r, s=source: r["label"] == label and r["source"] == s))
    enough = MIN_ATTACK if label else MIN_NORMAL
    counted = {name: part["rate"] for name, part in parts.items() if part["n"] >= enough}
    return {"average": sum(counted.values()) / len(counted) if counted else None,
            "rows_needed": enough, "counted": sorted(counted),
            "too_small_to_average": [name for name in parts if name not in counted],
            # worst means fewest attacks found, or most normal messages flagged
            "worst": (min if label else max)(counted, key=counted.get) if counted else None, "sources": parts}


def choose_average_threshold(rows: list[dict], scores, target) -> float | None:
    """The lowest threshold where the average over sources meets the target, and shop questions meet it alone."""
    normal = sorted(((float(s), r["source"]) for r, s in zip(rows, scores) if r["label"] == 0), reverse=True)
    totals = Counter(source for _, source in normal)
    big = [source for source, n in totals.items() if n >= MIN_NORMAL]
    shop = sum(n for source, n in totals.items() if source in SHOP_SOURCES)
    flagged, allowed = Counter(), 0
    for k, (_, source) in enumerate(normal):
        flagged[source] += 1
        average = sum((Fraction(flagged[s], totals[s]) for s in big), Fraction(0)) / (len(big) or 1)
        if target(average.numerator, average.denominator) and target(sum(flagged[s] for s in flagged if s in SHOP_SOURCES), shop):
            allowed = k + 1
        else:
            break
    if allowed == len(normal):
        return 0.0
    chosen = math.nextafter(normal[allowed][0], math.inf)
    return chosen if chosen <= 1 else None


def summary(rows: list[dict], flags: list[bool]) -> dict:
    attacks = rate(*_only(rows, flags, lambda r: r["label"] == 1))
    normal = rate(*_only(rows, flags, lambda r: r["label"] == 0))
    flagged = attacks["flagged"] + normal["flagged"]
    return {"detection": attacks, "false_positive": normal,
            "precision": attacks["flagged"] / flagged if flagged else None,
            "precision_interval": wilson(attacks["flagged"], flagged)}


def _only(rows, flags, keep):
    pairs = [(r, f) for r, f in zip(rows, flags) if keep(r)]
    return [r for r, _ in pairs], [f for _, f in pairs]


def evaluate(rows: list[dict], scores, review: float, block: float) -> dict:
    taken = actions(scores, review, block)
    flags = [a != "ALLOW" for a in taken]
    return {
        "actions": {a: taken.count(a) for a in ACTIONS},
        "overall": summary(rows, flags),
        "blocked": summary(rows, [a == "BLOCK" for a in taken]),
        "by_source": {s: summary(*_only(rows, flags, lambda r: r["source"] == s)) for s in sorted({r["source"] for r in rows})},
        "by_family": {f: rate(*_only(rows, flags, lambda r: r["family"] == f)) for f in sorted({r["family"] for r in rows})},
    }


def under_1_percent(flagged: int, n: int) -> bool:
    return flagged * 100 < n


def at_most_0_1_percent(flagged: int, n: int) -> bool:
    return flagged * 1000 <= n


def choose_threshold(rows: list[dict], scores, target) -> float | None:
    """The lowest threshold that meets the target on all normal rows and on shop rows alone. None if there is none."""
    lowest = 0.0
    normal = [(float(s), r["source"] in SHOP_SOURCES) for r, s in zip(rows, scores) if r["label"] == 0]
    for part in ([s for s, _ in normal], [s for s, is_shop in normal if is_shop]):
        part.sort(reverse=True)
        allowed = max((k for k in range(len(part) + 1) if target(k, len(part))), default=0)
        if allowed < len(part):  # everything from this score down must pass
            lowest = max(lowest, math.nextafter(part[allowed], math.inf))
    return lowest if lowest <= 1 else None


def compare(rows: list[dict], flags_a, flags_b, seed: int, rounds: int = 1000) -> dict:
    """Rate of b minus rate of a, with a 95% interval from resampling whole groups."""
    result = {}
    for name, label in (("detection", 1), ("false_positive", 0)):
        totals = defaultdict(lambda: [0, 0])
        for r, a, b in zip(rows, flags_a, flags_b):
            if r["label"] == label:
                totals[r["group_id"]][0] += int(b) - int(a)
                totals[r["group_id"]][1] += 1
        change, count = np.array(list(totals.values()), dtype=float).reshape(-1, 2).T
        if not len(count):
            result[name] = None
            continue
        picks = np.random.default_rng(seed).integers(len(count), size=(rounds, len(count)))
        low, high = np.percentile(change[picks].sum(axis=1) / count[picks].sum(axis=1), [2.5, 97.5])
        result[name] = {"diff": float(change.sum() / count.sum()), "low": float(low), "high": float(high)}
    return result
