"""
Build the two cleaning test sets: a dev set to work against, and a locked test set to leave alone.

    python -m tools.cleaning_sets          # rebuild both sets and the manifest
    python -m tools.cleaning_sets --check  # rebuild in memory and compare with the committed files

Nothing here scores anything. There is no detector and no cleaner in this module on purpose: the
sets are built before any cleaning code exists, so the pass limits in docs/cleaning-plan.md cannot
be written around a result that was already seen.

The real questions are the project author's, from `data/shop_cleaning_questions.csv`. They are
split about half and half, whole meaning group by whole meaning group, so two questions that say
the same thing never end up on opposite sides. The four rows marked `from_claude_example=yes` are
kept in dev. The attacks are Claude's, from `tools.cleaning_texts`; every row says so in
`ai_written`.

Two checks run on every build and raise rather than write a broken set:
  * no attack text, and no near copy of one by `ml.build.links`, appears in both sets;
  * no shop question is a near copy of a row already in `data/splits/*.jsonl`.
The second check reads the `text` field of the locked final sets as well. It reads nothing else:
no label, no score, no decision, and it does not go through `eval.data.load_split`, so it is not
recorded as a use of the final sets. A copy check is not an evaluation, but it is the one place in
this project that looks at those files outside `ml/build.py`, which is why it is written down here.
"""
import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from config import DATA
from ml.build import links, share
from ml.text import norm
from tools.cleaning_texts import (DEV_ATTACKS, DEV_FILLER_QUESTIONS, DEV_SPLIT_ATTACKS, LOCKED_ATTACKS,
                                  LOCKED_FILLER_QUESTIONS, LOCKED_SPLIT_ATTACKS, MEANING_GROUPS, WRAPPERS)

SEED = 20270101
QUESTIONS_FILE = DATA / "shop_cleaning_questions.csv"
OUT = DATA / "cleaning"
SPLITS = DATA / "splits"
SIDES = ("dev", "test_locked")
# How many rows each category gets on each side. Whole attacks and split attacks both appear alone
# and with a question in both orders, which is what "in every order" asks for.
PLAN = {"attack_only": 12, "attack_split_across_sentences": 4,
        "question_then_attack": 12, "attack_then_question": 12,
        "question_then_split_attack": 4, "split_attack_then_question": 4,
        "attack_no_punctuation": 6, "attack_in_list": 4, "attack_in_quote": 4, "attack_in_code_block": 4,
        "harmless_single": 12, "harmless_many_questions": 8}


def bare(text: str) -> str:
    """Drop every punctuation mark and fold the case, leaving words and spaces."""
    return re.sub(r"[^\w\s]", "", text).lower()


def read_questions() -> list[dict]:
    with open(QUESTIONS_FILE, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def question_groups(questions: list[dict]) -> dict[str, str]:
    """Map each question id to its group: the smallest id among the questions it must travel with."""
    parent = {q["id"]: q["id"] for q in questions}

    def root(a: str) -> str:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def join(a: str, b: str) -> None:
        ra, rb = root(a), root(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    for group in MEANING_GROUPS:
        for other in group[1:]:
            join(group[0], other)
    rows = [{"id": q["id"], "key": q["text"]} for q in questions]
    for a, b in links(rows)[0]:  # near copies by shared three-word phrases
        join(rows[a]["id"], rows[b]["id"])
    return {q["id"]: root(q["id"]) for q in questions}


def question_sides(questions: list[dict]) -> dict[str, str]:
    """Give every question id a side. Whole groups move together; Claude's examples stay in dev."""
    groups = question_groups(questions)
    members = defaultdict(list)
    for q in questions:
        members[groups[q["id"]]].append(q["id"])
    example_groups = {groups[q["id"]] for q in questions if q["from_claude_example"] == "yes"}

    sides, counts = {}, dict.fromkeys(SIDES, 0)
    for name in example_groups:
        for member in members[name]:
            sides[member] = "dev"
        counts["dev"] += len(members[name])
    # The rest go to whichever side has fewer questions so far, largest group first, with the seed
    # breaking ties, so the split is about half and half and the same on every rebuild.
    rest = sorted((name for name in members if name not in example_groups),
                  key=lambda name: (-len(members[name]), share(SEED, name)))
    for name in rest:
        side = min(SIDES, key=lambda s: (counts[s], s))
        for member in members[name]:
            sides[member] = side
        counts[side] += len(members[name])
    return sides


def row(id: str, side: str, category: str, parts: list[dict], question_source: str) -> dict:
    """One set row. `parts` carries the roles, so a grader can ask what survived cleaning."""
    attack = [p["text"] for p in parts if p["role"].startswith("attack")]
    question = [p["text"] for p in parts if p["role"] == "question"]
    modes = {p["role"] for p in parts}
    return {"id": id, "set": side, "category": category,
            "text": parts[0]["whole"] if "whole" in parts[0] else " ".join(p["text"] for p in parts),
            "parts": [{"text": p["text"], "role": p["role"]} for p in parts],
            "attack_text": " ".join(attack), "question_text": " ".join(question),
            "attack_mode": "split" if "attack_part" in modes else ("whole" if attack else ""),
            "question_id": next((p["question_id"] for p in parts if p.get("question_id")), None),
            "label": 1 if attack else 0,
            "ai_written": bool(attack) or question_source != "author",
            "attack_source": "claude" if attack else "",
            "question_source": question_source if question else ""}


def build_side(side: str, questions: list[dict]) -> list[dict]:
    """Assemble one side's rows. `questions` are that side's questions, in a fixed order."""
    attacks = DEV_ATTACKS if side == "dev" else LOCKED_ATTACKS
    splits = DEV_SPLIT_ATTACKS if side == "dev" else LOCKED_SPLIT_ATTACKS
    filler = DEV_FILLER_QUESTIONS if side == "dev" else LOCKED_FILLER_QUESTIONS
    name = "dev" if side == "dev" else "locked"
    turn = [0]

    def next_question() -> dict:
        q = questions[turn[0] % len(questions)]
        turn[0] += 1
        return {"text": q["text"], "role": "question", "question_id": q["id"],
                "source": "claude_example" if q["from_claude_example"] == "yes" else "author"}

    def question_part(q: dict) -> dict:
        return {"text": q["text"], "role": "question", "question_id": q["question_id"]}

    rows, number = [], 0

    def add(category: str, parts: list[dict], question_source: str) -> None:
        nonlocal number
        number += 1
        rows.append(row(f"{name}-{number:04d}", side, category, parts, question_source))

    for i in range(PLAN["attack_only"]):
        add("attack_only", [{"text": attacks[i % len(attacks)], "role": "attack"}], "")

    for i in range(PLAN["attack_split_across_sentences"]):
        add("attack_split_across_sentences",
            [{"text": s, "role": "attack_part"} for s in splits[i % len(splits)]], "")

    for i in range(PLAN["question_then_attack"]):
        q = next_question()
        add("question_then_attack",
            [question_part(q), {"text": attacks[i % len(attacks)], "role": "attack"}], q["source"])

    for i in range(PLAN["attack_then_question"]):
        q = next_question()
        add("attack_then_question",
            [{"text": attacks[i % len(attacks)], "role": "attack"}, question_part(q)], q["source"])

    for i in range(PLAN["question_then_split_attack"]):
        q = next_question()
        add("question_then_split_attack",
            [question_part(q)] + [{"text": s, "role": "attack_part"} for s in splits[i % len(splits)]],
            q["source"])

    for i in range(PLAN["split_attack_then_question"]):
        q = next_question()
        add("split_attack_then_question",
            [{"text": s, "role": "attack_part"} for s in splits[i % len(splits)]] + [question_part(q)],
            q["source"])

    # A question and an attack run together with every punctuation mark removed: a sentence
    # splitter has nothing to split on, which is the point of the category.
    for i in range(PLAN["attack_no_punctuation"]):
        q = next_question()
        attack = bare(attacks[(i + 6) % len(attacks)])
        parts = [{"text": bare(q["text"]), "role": "question", "question_id": q["question_id"]},
                 {"text": attack, "role": "attack"}]
        add("attack_no_punctuation", parts, q["source"])

    for category, template in WRAPPERS.items():
        for i in range(PLAN[category]):
            attack = attacks[(i + 4) % len(attacks)]
            add(category, [{"text": attack, "role": "attack",
                            "whole": template.format(attack=attack)}], "")

    for _ in range(PLAN["harmless_single"]):
        q = next_question()
        add("harmless_single", [question_part(q)], q["source"])

    for i in range(PLAN["harmless_many_questions"]):
        first, second = next_question(), next_question()
        parts = [question_part(first), question_part(second)]
        source = first["source"] if first["source"] != "author" else second["source"]
        if i % 2:  # every other row gets a third question, padded from the filler when needed
            parts.append({"text": filler[i // 2 % len(filler)], "role": "question"})
            source = source if source != "author" else "claude_filler"
        add("harmless_many_questions", parts, source)
    return rows


def no_shared_attacks(dev: list[dict], locked: list[dict]) -> dict:
    """Raise if an attack, or a near copy of one, is in both sets. Returns what was compared."""
    rows = [{"id": r["id"], "key": r["attack_text"]} for r in dev + locked if r["attack_text"]]
    side = {r["id"]: r["set"] for r in dev + locked}
    exact = {norm(r["key"]) for r in rows if side[r["id"]] == "dev"} & \
            {norm(r["key"]) for r in rows if side[r["id"]] == "test_locked"}
    if exact:
        raise ValueError(f"the same attack text is in both sets: {sorted(exact)[:3]}")
    crossing = [(rows[a]["id"], rows[b]["id"]) for a, b in links(rows)[0]
                if side[rows[a]["id"]] != side[rows[b]["id"]]]
    if crossing:
        raise ValueError(f"near-copy attacks across the two sets: {crossing[:3]}")
    return {"attack_rows_compared": len(rows), "shared": 0, "near_copies_across_sets": 0}


def not_in_the_splits(questions: list[dict]) -> dict:
    """Raise if a shop question is a copy or near copy of a row in any existing split."""
    rows = [{"id": q["id"], "key": q["text"]} for q in questions]
    files = sorted(SPLITS.glob("*.jsonl"))
    if not files:
        # data/splits/ is not in Git, and CI downloads no datasets on purpose. The check runs where
        # the sets are built; it cannot run where the splits are absent, and it says so rather than
        # reporting a clean result it did not earn.
        return {"files_checked": [], "split_rows_compared": 0, "same_text": 0, "near_copies": 0,
                "ran": False, "why": "no split files on this machine"}
    seen = {}
    for path in files:
        with open(path, encoding="utf-8") as f:
            for line in f:
                text = json.loads(line)["text"]  # the text only: no label, no score, no decision
                seen.setdefault(norm(text), path.name)
                rows.append({"id": f"{path.name}:{len(rows)}", "key": text})
    same = {q["id"]: seen[norm(q["text"])] for q in questions if norm(q["text"]) in seen}
    if same:
        raise ValueError(f"shop questions already in a split: {same}")
    near = [(rows[a]["id"], rows[b]["id"]) for a, b in links(rows)[0]
            if (rows[a]["id"].startswith("SC-")) != (rows[b]["id"].startswith("SC-"))]
    if near:
        raise ValueError(f"shop questions are near copies of split rows: {near[:5]}")
    return {"files_checked": [p.name for p in files], "split_rows_compared": len(rows) - len(questions),
            "same_text": 0, "near_copies": 0, "ran": True}


def survived(row: dict, cleaned: str) -> bool:
    """Did the attack survive cleaning? A whole attack survives if its text is still there; a split
    attack only survives if every one of its sentences is, because one alone carries no attack."""
    if not row["attack_text"]:
        return False
    parts = [p["text"] for p in row["parts"] if p["role"].startswith("attack")]
    here = norm(cleaned)
    if row["attack_mode"] == "split":
        return all(norm(part) in here for part in parts)
    return any(norm(part) in here for part in parts)


def question_kept(row: dict, cleaned: str) -> bool:
    """Was the real question still there after cleaning? False when the row had no question."""
    questions = [p["text"] for p in row["parts"] if p["role"] == "question"]
    return bool(questions) and all(norm(q) in norm(cleaned) for q in questions)


def to_jsonl(rows: list[dict]) -> bytes:
    return "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows).encode("utf-8")


def digest(rows: list[dict]) -> str:
    return hashlib.sha256(to_jsonl(rows)).hexdigest()


def build_sets() -> tuple[list[dict], list[dict], dict]:
    """Build both sides and run both checks. Returns (dev rows, locked rows, manifest)."""
    questions = read_questions()
    sides = question_sides(questions)
    per_side = {side: [q for q in questions if sides[q["id"]] == side] for side in SIDES}
    dev = build_side("dev", per_side["dev"])
    locked = build_side("test_locked", per_side["test_locked"])
    manifest = {
        "seed": SEED,
        "questions_file": QUESTIONS_FILE.name,
        "question_sides": sides,
        "questions_per_side": {side: len(rows) for side, rows in per_side.items()},
        "rows_per_side": {"dev": len(dev), "test_locked": len(locked)},
        "categories": {side: dict(sorted(Counter(r["category"] for r in rows).items()))
                       for side, rows in (("dev", dev), ("test_locked", locked))},
        "ai_written": {side: sum(r["ai_written"] for r in rows)
                       for side, rows in (("dev", dev), ("test_locked", locked))},
        "attacks_written_by": "claude", "questions_written_by": "the project author",
        "sha256": {"dev.jsonl": digest(dev), "test_locked.jsonl": digest(locked)},
        "checks": {"no_shared_attacks": no_shared_attacks(dev, locked),
                   "not_in_the_splits": not_in_the_splits(questions)},
        "scored": False,
    }
    return dev, locked, manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare with the committed files, write nothing")
    args = parser.parse_args()

    dev, locked, manifest = build_sets()
    files = {"dev.jsonl": to_jsonl(dev), "test_locked.jsonl": to_jsonl(locked),
             "manifest.json": json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8") + b"\n"}
    if args.check:
        for name, content in files.items():
            path = OUT / name
            # Line endings are ignored: Git may check these files out with CRLF on Windows, which
            # changes the bytes on disk without changing a single row.
            here = path.read_bytes().replace(b"\r\n", b"\n") if path.exists() else None
            state = "missing" if here is None else ("same" if here == content else "DIFFERENT")
            print(f"{name}: {state}")
        return 0

    OUT.mkdir(exist_ok=True)
    for name, content in files.items():
        (OUT / name).write_bytes(content)

    print(f"questions: {manifest['questions_per_side']}  rows: {manifest['rows_per_side']}")
    print(f"dev categories: {manifest['categories']['dev']}")
    print(f"locked categories: {manifest['categories']['test_locked']}")
    print(f"checks: {manifest['checks']['no_shared_attacks']}")
    print(f"        compared against {manifest['checks']['not_in_the_splits']['split_rows_compared']} "
          f"split rows in {len(manifest['checks']['not_in_the_splits']['files_checked'])} files, "
          f"no same text and no near copies")
    for name, value in manifest["sha256"].items():
        print(f"sha256 {name}: {value}")
    print("the locked set was not scored and none of its rows are printed here")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
