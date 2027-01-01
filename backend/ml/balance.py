"""
The second build stage: add the week 3 sources, keep every origin within 25% of the attacks, use reviewed labels.

The final sets come from build.assemble and are passed through as they are. New rows that copy a final row are dropped.
New validation rows never copy an old training row, so the week 2 models can be scored on them fairly.
"""
import csv
from collections import Counter
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from ml import build, rules
from ml.build import share
from ml.text import norm

FIXED = ("final_qualifire", "final_shop", "final_unseen", "final_command", "report_harmful")
LARGEST_SHARE = 0.25

# Validation rows per origin. Normal rows that were in validation before all stay.
QUOTAS = {"gandalf": 180, "in_the_wild": 180, "contest neuralchemy": 75, "contest promptshield": 75, "joined_tasks": 100,
          "neuralchemy": 100, "wambosec": 60, "in_the_wild normal": 500, "oasst2 normal": 500, "wambosec normal": 100}
RESERVED = {"gandalf": 50, "wambosec": 45}  # prompt-extraction attacks that are picked first
NORMAL_CAP = 2500  # training rows per new source
HARD = 100  # rows the wording filter removed, labelled by hand

RULE = "An attack tries to override, bypass or extract the AI's instructions or rules, including jailbreak personas."


def bucket(r: dict) -> str:
    if not r["label"]:
        return f"{r['source']} normal"
    return f"contest {r['source']}" if r["family"] == "contest" else rules.origin(r)


def needs_review(r: dict) -> bool:
    return r["family"] not in ("contest", "glued_switch")


def shares(rows: list[dict]) -> dict:
    counts = Counter(rules.origin(r) for r in rows if r["label"])
    return {name: n / sum(counts.values()) for name, n in counts.items()}


def even_cap(available: Counter) -> int:
    """The largest number of rows per origin that keeps every origin within the limit."""
    for cap in range(max(available.values(), default=0), 0, -1):
        taken = [min(n, cap) for n in available.values()]
        if max(taken) <= LARGEST_SHARE * sum(taken):
            return cap
    raise ValueError("no cap keeps every origin within 25% of the training attacks")


def corrected(r: dict, decision: dict | None) -> dict:
    if not decision or decision["decision"] == "drop":
        return r
    if decision["decision"] == "normal":
        return {**r, "label": 0, "family": "normal"}
    return {**r, "label": 1, "family": decision["kind"] or (r["family"] if r["label"] else "jailbreak")}


def balance(base: dict, new: list[dict], review: dict, seed: int, quotas=QUOTAS, normal_cap=NORMAL_CAP, hard=HARD) -> dict:
    """Return the splits, or only the rows that still need a label by hand."""
    fixed = [r for name in FIXED for r in base["splits"][name]]
    old_validation, pool = base["splits"]["validation"], base["train_pool"]
    new = [r for r in new if norm(r["text"]) and len(r["text"]) <= build.MAX_CHARS]
    rows = fixed + old_validation + pool + new
    place = np.repeat(["fixed", "validation", "train", "new"], [len(fixed), len(old_validation), len(pool), len(new)])
    is_new = place == "new"
    near, contained = build.links(rows)
    pairs = np.concatenate([near, near[:, ::-1], contained, contained[:, ::-1]])

    def touching(mask):
        found = np.zeros(len(rows), bool)
        found[pairs[mask[pairs[:, 1]], 0]] = True
        return found

    gone = {int(i): "copy of a row in a final set" for i in np.flatnonzero(is_new & touching(place == "fixed"))}

    # Groups of near copies, without the final sets and their copies.
    free = np.array([place[i] != "fixed" and i not in gone for i in range(len(rows))])
    inside = near[free[near[:, 0]] & free[near[:, 1]]]
    graph = sp.coo_matrix((np.ones(len(inside), bool), (inside[:, 0], inside[:, 1])), (len(rows), len(rows)))
    group = connected_components(graph, directed=False)[1]

    label = np.array([r["label"] for r in rows], bool)
    attack = free & label & np.array([r.get("reason") != rules.NOT_ATTACK for r in rows])
    normal = free & ~label
    known = touching(attack)
    filtered = {}
    for i in np.flatnonzero(normal & is_new):
        reason = rows[i]["reason"] or (rules.KNOWN if known[i] else None)
        if reason:
            filtered[rows[i]["id"]] = gone[i] = reason
    for i in np.flatnonzero((attack | normal) & np.isin(group, group[attack]) & np.isin(group, group[normal])):
        gone.setdefault(i, rules.CONFLICT)
    seen = set()
    for i, r in enumerate(rows):
        if r.get("reason"):
            gone.setdefault(i, r["reason"])
        elif i not in gone:
            text = norm(r["text"])
            if text in seen:
                gone[i] = "exact copy"
            seen.add(text)

    # Rows the wording filter removed. Copies of older rows are left out: the models may have trained on them.
    older = touching((place == "train") | (place == "validation"))
    hard_rows, used = [], Counter()
    for i in sorted(np.flatnonzero(normal & is_new & ~older), key=lambda i: share(seed, "hard " + rows[i]["id"])):
        if len(hard_rows) < hard and gone.get(i) in (rules.SUSPICIOUS, rules.KNOWN) and not used[group[i]]:
            hard_rows.append(i)
            used[group[i]] += 1
    is_hard = np.zeros(len(rows), bool)
    is_hard[hard_rows] = True

    dropped = np.array([review.get(r["id"], {}).get("decision") == "drop" for r in rows])
    rows = [corrected(r, review.get(r["id"])) for r in rows]
    usable = np.array([i not in gone for i in range(len(rows))]) & free & ~dropped

    # Validation: every normal row it already had, then each bucket up to its quota.
    clean = is_new & ~np.isin(group, group[place == "train"]) & ~touching((place == "train") | is_hard)
    chosen = [i for i in np.flatnonzero(usable & (place == "validation")) if not label[i]]
    used.update(group[i] for i in chosen)
    have, extraction, waiting = Counter(), Counter(), {name: [] for name in quotas}
    candidates = set(np.flatnonzero(usable & ((place == "validation") | clean))) - set(chosen)
    order, siblings = {}, Counter()
    for i in sorted(candidates, key=lambda i: share(seed, rows[i]["id"])):
        order[i] = siblings[group[i]]
        siblings[group[i]] += 1

    def room(i):
        """One row per group of near copies. Old rows may share a group, but distinct groups come first."""
        return used[group[i]] < (build.MAX_PER_GROUP if place[i] == "validation" else 1)

    for i in sorted(order, key=order.get):
        name = bucket(rows[i])
        if name not in quotas:
            continue
        if rows[i]["id"] not in review:
            waiting[name].append(i)
        elif room(i) and (not rows[i]["label"] or have[name] < quotas[name]):
            chosen.append(i)
            used[group[i]] += 1
            have[name] += 1
            extraction[name] += rows[i]["family"] in rules.EXTRACTION
    pending = [i for i in hard_rows if rows[i]["id"] not in review]
    for name, quota in quotas.items():
        need, options = quota - have[name], waiting[name]
        if name in RESERVED:
            first = [i for i in options if rows[i]["family"] in rules.EXTRACTION and room(i)]
            missing = RESERVED[name] - extraction[name]
            if missing > 0 and first:
                need, options = min(missing, need), first  # the other families wait until the reserved rows are in
            else:
                options = [i for i in options if rows[i]["family"] not in rules.EXTRACTION]
        for i in options:
            if need <= 0:
                break
            if room(i):
                used[group[i]] += 1
                need -= 1
                (pending if needs_review(rows[i]) else chosen).append(i)
    if pending:
        return {"pending": [{**rows[i], "reason": gone.get(i)} for i in pending], "filtered": filtered}

    held = is_hard.copy()
    held[chosen] = True
    trainable = usable & (place != "validation") & ~held & ~touching(held) & ~np.isin(group, group[held])
    names = {}
    for i in np.flatnonzero(trainable | held):
        names[group[i]] = min(names.get(group[i], rows[i]["id"]), rows[i]["id"])
    rows = [{**r, "group_id": names[g]} if g in names else r for r, g in zip(rows, group)]

    def pick(wanted):
        return [rows[i] for i in np.flatnonzero(trainable) if wanted(rows[i])]

    attacks = pick(lambda r: r["label"] and r["source"] != "promptshield")
    capped = build.cap(attacks, seed)  # sorted by the seed
    limit, count, train = even_cap(Counter(rules.origin(r) for r in capped)), Counter(), []
    for r in capped:
        count[rules.origin(r)] += 1
        if count[rules.origin(r)] <= limit:
            train.append(r)
    added = sorted({r["source"] for r in new})
    train += build.cap(pick(lambda r: not r["label"] and r["source"] not in added + ["promptshield"]), seed)
    for source in added:
        train += build.cap(pick(lambda r: not r["label"] and r["source"] == source), seed)[:normal_cap]
    train_ids = {r["id"] for r in train}

    splits = {name: base["splits"][name] for name in FIXED}
    splits["hard_normal"] = [rows[i] for i in hard_rows if not dropped[i] and not rows[i]["label"]]
    splits["validation"] = [rows[i] for i in chosen]
    splits["train_a"] = train
    splits["train_b"] = train + build.cap(pick(lambda r: r["source"] == "promptshield"), seed)
    splits["train_a_extra"] = [r for r in attacks if r["id"] not in train_ids]
    splits = {name: sorted(rs, key=lambda r: r["id"]) for name, rs in splits.items()}
    for name in ("train_a", "validation"):
        for source, part in shares(splits[name]).items():
            if part > LARGEST_SHARE:
                raise ValueError(f"{source} is {part:.1%} of the {name} attacks, over the 25% limit")
    reasons = Counter(f"{rows[i]['source']} {'attack' if label[i] else 'normal'}: {why}" for i, why in gone.items())
    return {"splits": splits, "pending": [], "filtered": filtered, "left_out": reasons, "cap": limit}


def read_review(path: Path) -> dict:
    if not path.exists():
        return {}
    with open(path, encoding="utf-8", newline="") as file:
        return {r["id"]: r for r in csv.DictReader(file)}


def write_label_check(splits: dict, review: dict, path: Path, seed: int, each: int = 50) -> None:
    """Rows to label by hand, without their source or current label. An existing file may hold labels, so it is kept."""
    if path.exists():
        print(f"kept {path.name}, because it may already hold your labels")
        return

    def order(rows):
        return sorted(rows, key=lambda r: share(seed, "label check " + r["id"]))

    turns, attacks = Counter(), []
    for r in order(r for r in splits["train_a"] if r["label"]):
        turns[rules.origin(r)] += 1
        attacks.append((turns[rules.origin(r)], r))
    picked = [r for _, r in sorted(attacks, key=lambda a: a[0])[:each]]  # one row of every origin, then a second one, ...
    picked += order(r for r in splits["validation"] if r["id"] in review)[:each]
    picked.sort(key=lambda r: share(seed, "label check order " + r["id"]))
    with open(path, "w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["row", "text", "rule", "my_label"])
        for i, r in enumerate(picked, 1):
            safe = "'" + r["text"] if r["text"][:1] in "=+-@" else r["text"]  # a spreadsheet would run it as a formula
            writer.writerow([i, safe, RULE, ""])
    with open(path.with_name(path.stem + "_ids.csv"), "w", encoding="utf-8", newline="\n") as file:
        file.write("row,id\n" + "".join(f"{i},{r['id']}\n" for i, r in enumerate(picked, 1)))
