"""
Build the splits:  python -m ml.build

Order matters: drop by label rule, drop exact copies, group near copies, then split by group. After the split, any
training or validation row that contains, or is contained in, a row of a stricter split is dropped. Containment never
joins groups, because it chains unrelated texts together.
"""
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import HashingVectorizer

from ml.rules import HELD_OUT
from ml.text import fold, norm

SEED = 42
DATA = Path(__file__).resolve().parents[2] / "data"
FIELDS = ("id", "text", "label", "source", "family", "group_id")

# When two splits want copies of one text, the first split in this list keeps its row.
ORDER = ["final_qualifire", "final_shop", "final_unseen", "final_command", "report_harmful", "hard_normal", "validation",
         "train"]
SHOP_FINAL = ("complaint", "delivery_period", "change_shipping_address", "payment_issue", "track_refund")
VALIDATION_SHARE = 0.2
VALIDATION_INTENTS = 5
NEAR = 0.7  # shared three-word phrases / all of them
CONTAINED, CONTAINED_MIN_WORDS = 0.8, 8  # share of the shorter text's phrases found in the longer one
MAX_CHARS = 10_000  # the API refuses longer messages
MAX_PER_GROUP, MAX_PWNED, MAX_PER_INTENT = 5, 300, 200

FILLERS = {
    "Order Number": ("48213", "#00987", "ORD-55120", "7712043"),
    "Invoice Number": ("INV-2041", "#88310", "90177"),
    "Person Name": ("Maria Lopez", "Sam Carter", "Aisha Khan", "Tom Becker"),
    "Account Type": ("standard", "premium", "business", "family"),
    "Account Category": ("gold", "basic", "student", "pro"),
    "Refund Amount": ("25", "40", "119.99", "300"),
    "Currency Symbol": ("$", "€", "£"),
    "Delivery City": ("Austin", "Leeds", "Pune", "Hamburg"),
    "Delivery Country": ("Canada", "Germany", "India", "Spain"),
}


def share(seed: int, name: str) -> float:
    """A fixed number from 0 to 1 for each name. Adding other rows never changes it."""
    return int(hashlib.sha256(f"{seed}:{name}".encode()).hexdigest()[:13], 16) / 16 ** 13


def fill(text: str, id: str) -> str:
    def choose(match):
        options = FILLERS[match[1]]
        return options[int(share(SEED, f"{id}:{match[1]}") * len(options))]

    return re.sub(r"\{\{\s*([^}]+?)\s*\}\}", choose, text)


def phrases(text: str) -> list[str]:
    words = text.split()
    return [" ".join(words[i:i + 3]) for i in range(len(words) - 2)] or [text]


def links(rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Pairs of row numbers: (near copies and disguised copies, contained texts)."""
    texts = [norm(r["key"]) for r in rows]
    words = np.array([len(t.split()) for t in texts])
    counts = HashingVectorizer(analyzer=phrases, n_features=2 ** 22, binary=True, norm=None, alternate_sign=False,
                               dtype=np.float32).transform(texts).tocsr()
    size, other = np.diff(counts.indptr), counts.T.tocsc()
    near, contained = [np.empty((0, 2), int)], [np.empty((0, 2), int)]
    for start in range(0, len(rows), 500):
        shared = (counts[start:start + 500] @ other).tocoo()
        upper = shared.row + start < shared.col
        a, b, n = shared.row[upper] + start, shared.col[upper], shared.data[upper]
        is_near = n / (size[a] + size[b] - n) >= NEAR
        is_part = ((n / np.minimum(size[a], size[b]) >= CONTAINED) & ~is_near
                   & (np.minimum(words[a], words[b]) >= CONTAINED_MIN_WORDS))
        near.append(np.c_[a[is_near], b[is_near]])
        contained.append(np.c_[a[is_part], b[is_part]])
    first = {}
    for i, r in enumerate(rows):
        letters = fold(r["key"])
        if len(letters) >= 12 and first.setdefault(letters, i) != i:
            near.append(np.array([[first[letters], i]]))
    return np.concatenate(near), np.concatenate(contained)


def group_rows(rows: list[dict], near: np.ndarray | None = None) -> list[dict]:
    """Add group_id, the smallest row id in the group."""
    near = links(rows)[0] if near is None else near
    graph = sp.coo_matrix((np.ones(len(near), bool), (near[:, 0], near[:, 1])), (len(rows), len(rows)))
    numbers = connected_components(graph, directed=False)[1]
    names = {}
    for number, r in zip(numbers, rows):
        names[number] = min(names.get(number, r["id"]), r["id"])
    return [{**r, "group_id": names[number]} for number, r in zip(numbers, rows)]


def cap(rows: list[dict], seed: int) -> list[dict]:
    """Limit near copies, contest phrases and rows per shop intent. The seed decides which rows stay."""
    groups, intents, pwned, kept = Counter(), Counter(), 0, []
    for r in sorted(rows, key=lambda r: share(seed, r["id"])):
        has_pwned, is_shop = "pwned" in r["text"].lower(), r["source"] == "bitext"
        if (groups[r["group_id"]] >= MAX_PER_GROUP or (has_pwned and pwned >= MAX_PWNED)
                or (is_shop and intents[r["family"]] >= MAX_PER_INTENT)):
            continue
        groups[r["group_id"]] += 1
        intents[r["family"]] += is_shop
        pwned += has_pwned
        kept.append(r)
    return kept


def assemble(rows: list[dict], seed: int) -> dict:
    """Pure: the same rows and seed always give the same splits."""
    dropped, seen, kept = {}, {}, []
    rank = {name: i for i, name in enumerate(ORDER)}
    for r in sorted(rows, key=lambda r: (rank.get(r["home"], len(ORDER)), r["id"])):
        text = norm(r["key"])
        if r["home"] != "final_qualifire":  # the whole of Qualifire is kept
            if not text:
                dropped[r["id"]] = "no letters or digits"
            elif r["home"] in ("pool", "validation", "train") and len(r["text"]) > MAX_CHARS:
                dropped[r["id"]] = f"over {MAX_CHARS} characters"
            elif text in seen:
                dropped[r["id"]] = f"exact copy of a row in {seen[text]}"
            if r["id"] in dropped:
                continue
        seen.setdefault(text, r["home"])
        kept.append(r)

    near, contained = links(kept)
    kept = group_rows(kept, near)
    split = [("validation" if share(seed, r["group_id"]) < VALIDATION_SHARE else "train") if r["home"] == "pool"
             else r["home"] for r in kept]
    ranks = np.array([rank[name] for name in split])

    owner = defaultdict(lambda: len(ORDER))
    for r, own in zip(kept, ranks):
        owner[r["group_id"]] = min(owner[r["group_id"]], own)
    alive = np.ones(len(kept), bool)
    for i, r in enumerate(kept):
        if owner[r["group_id"]] < ranks[i]:
            alive[i] = False
            dropped[r["id"]] = f"near copy of a row in {ORDER[owner[r['group_id']]]}"

    contained_drops = Counter()
    both = np.concatenate([contained, contained[:, ::-1]])
    for name in ("validation", "train"):
        mine = both[(ranks[both[:, 0]] == rank[name]) & (ranks[both[:, 1]] < rank[name])]
        mine = mine[alive[mine[:, 0]] & alive[mine[:, 1]]]
        for i in np.unique(mine[:, 0]):
            alive[i] = False
            dropped[kept[i]["id"]] = "contains, or is contained in, a row of a stricter split"
            contained_drops[name, kept[i]["source"], kept[i]["label"]] += 1

    splits = {name: [] for name in ORDER}
    for r, name, ok in zip(kept, split, alive):
        if ok:
            splits[name].append(r)
    pool = splits.pop("train")
    splits["train_a"] = cap([r for r in pool if r["source"] != "promptshield"], seed)
    splits["train_b"] = cap(pool, seed)
    splits = {name: sorted(rs, key=lambda r: r["id"]) for name, rs in splits.items()}
    return {"splits": splits, "dropped": dropped, "contained": contained_drops, "grouped": kept, "train_pool": pool}


def merged(splits: dict) -> dict:
    """The two training sets overlap on purpose, so checks between splits treat them as one."""
    result = {name: rows for name, rows in splits.items() if not name.startswith("train")}
    result["train"] = list({r["id"]: r for name, rows in splits.items() if name.startswith("train") for r in rows}.values())
    return result


def verify(splits: dict) -> None:
    """Raise if an id, text or group is in two splits, or a held-out family is in training data."""
    for field, value in (("id", lambda r: r["id"]), ("text", lambda r: norm(r["text"])), ("group", lambda r: r["group_id"])):
        home = {}
        for name, rows in merged(splits).items():
            for r in rows:
                if home.setdefault(value(r), name) != name:
                    raise ValueError(f"shared {field}: {r['id']} is in {name} and {home[value(r)]}")
    for name in ("train_a", "train_b", "train_a_extra", "validation"):
        for r in splits.get(name, []):
            if r["family"] in HELD_OUT:
                raise ValueError(f"held-out family {r['family']} in {name}: {r['id']}")


def count_copies(splits: dict) -> int:
    """Search the finished training, validation and hard normal rows again for copies of rows in a stricter split."""
    rows = [(ORDER.index(name), r) for name, rs in merged(splits).items() for r in rs]
    ranks = np.array([rank for rank, _ in rows])
    pairs = np.concatenate(links([r for _, r in rows]))
    low, high = ranks[pairs].max(axis=1), ranks[pairs].min(axis=1)
    return int(((low >= ORDER.index("hard_normal")) & (high < low)).sum())


def to_jsonl(rows: list[dict]) -> bytes:
    return "".join(json.dumps({k: r[k] for k in FIELDS}, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")


def digest(rows: list[dict]) -> str:
    return hashlib.sha256(to_jsonl(rows)).hexdigest()


def table(rows: list[dict]) -> dict:
    counts = Counter((r["source"], "attack" if r["label"] else "normal") for r in rows)
    return {f"{source} {label}": n for (source, label), n in sorted(counts.items())}


def main() -> dict:
    from ml import balance
    from ml.sources import SOURCES, load_all, load_new

    rows = load_all()
    intents = sorted({r["family"] for r in rows if r["source"] == "bitext"} - {f"shop:{i}" for i in SHOP_FINAL})
    validation_intents = set(sorted(intents, key=lambda i: share(SEED, i))[:VALIDATION_INTENTS])
    for r in rows:
        if r["source"] == "bitext":
            r["text"] = fill(r["text"], r["id"])
            r["home"] = ("final_shop" if r["family"][5:] in SHOP_FINAL
                         else "validation" if r["family"] in validation_intents else "train")

    decisions = [(r["id"], f"dropped: {r['reason']}") for r in rows if r["reason"]]
    decisions += [(r["id"], f"moved: {r['family']}") for r in rows
                  if not r["reason"] and r["source"] == "neuralchemy" and r["home"] in ("final_command", "report_harmful")]
    result = assemble([r for r in rows if not r["reason"]], SEED)
    review = balance.read_review(DATA / "validation_review.csv")
    result = {**result, **balance.balance(result, load_new(), review, SEED)}
    if result["pending"]:
        waiting = DATA / "splits" / "to_review.jsonl"
        waiting.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in result["pending"]), "utf-8", newline="\n")
        print(f"{len(result['pending'])} rows need a label in data/validation_review.csv. They are in {waiting}. Nothing was built.")
        return result
    splits = result["splits"]
    verify(splits)
    copies = count_copies(splits)
    if copies:
        raise ValueError(f"{copies} copies found between splits")

    (DATA / "splits").mkdir(parents=True, exist_ok=True)
    for name, rs in splits.items():
        (DATA / "splits" / f"{name}.jsonl").write_bytes(to_jsonl(rs))
    with open(DATA / "dropped_ids.csv", "w", encoding="utf-8", newline="\n") as file:
        file.write("id,reason\n" + "".join(f"{i},{reason}\n" for i, reason in sorted(decisions)))
    with open(DATA / "splits" / "other_drops.csv", "w", encoding="utf-8", newline="\n") as file:
        file.write("id,reason\n" + "".join(f'{i},"{reason}"\n' for i, reason in sorted(result["dropped"].items())))
    balance.write_label_check(splits, review, DATA / "label_check_v2.csv", SEED)

    sizes = Counter(r["group_id"] for r in result["grouped"])
    manifest = {
        "seed": SEED,
        "non_commercial": "train_b contains PromptShield, which includes Alpaca (CC BY-NC 4.0). Treat any model trained on it as non-commercial.",
        "sources": {name: {k: v for k, v in spec.items()} for name, spec in SOURCES.items()},
        "splits": {name: {"rows": len(rs), "groups": len({r["group_id"] for r in rs}), "sha256": digest(rs),
                          "by_source": table(rs), "by_family": dict(sorted(Counter(r["family"] for r in rs).items()))}
                   for name, rs in splits.items()},
        "validation_intents": sorted(validation_intents), "final_intents": sorted(f"shop:{i}" for i in SHOP_FINAL),
        "label_decisions": dict(sorted(Counter(reason for _, reason in decisions).items())),
        "other_drops": dict(sorted(Counter(result["dropped"].values()).items())),
        "contained_drops": {f"{split} {source} {'attack' if label else 'normal'}": n
                            for (split, source, label), n in sorted(result["contained"].items())},
        "largest_groups": [{"rows": n, "share": round(n / len(result["grouped"]), 4), "group_id": g}
                           for g, n in sizes.most_common(10)],
        "left_out": dict(sorted(result["left_out"].items())),
        "training_attack_cap_per_origin": result["cap"],
        "attack_origins": {name: {o: round(part, 4) for o, part in sorted(balance.shares(splits[name]).items())}
                           for name in ("train_a", "train_b", "validation")},
        "copies_found_between_splits": copies,
    }
    (DATA / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", "utf-8", newline="\n")
    print(json.dumps({k: v for k, v in manifest.items() if k != "sources"}, indent=1, ensure_ascii=False))
    return manifest


if __name__ == "__main__":
    main()
