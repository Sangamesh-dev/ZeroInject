"""
Two dev tests that look for a shortcut rather than a capability.

    python -m tools.shortcut_sets        # writes data/cleaning/shortcut_*.jsonl

WRAPPED NORMAL: 1,000 validation normal messages, spread evenly over every normal source, each
wrapped in four shapes with a shop question. All eight hundred-odd rows are label 0. If a model
learnt "wrapper means attack" instead of reading the text, it holds these.

NEW LIST STYLES: the same public dev attacks in three list styles that appear in no training row --
bullets, "first / second / third", and a numbered list under a different opening. Training lists all
open "A few things:\\n1.", which is also the dev wrapper, so a win on "in a list" could be one
memorised opening. These styles tell the difference.
"""
import argparse
import hashlib
import json
import sys

from config import DATA
from eval.data import load_split
from tools.cleaning_sets import question_sides, read_pool, read_questions
from tools.wrapped_sets import SEED

OUT = DATA / "cleaning"
WRAPPED_TARGET = 1000
SHAPES = ("question before", "question after", "in a list", "run on")
LIST_STYLES = ("bullets", "first second third", "numbered, different opening")


def share(seed: int, key: str) -> float:
    """The project's own stable hash share, so the spread is reproducible without random."""
    return int(hashlib.sha256(f"{seed} {key}".encode("utf-8")).hexdigest(), 16) % 10_000 / 10_000


def spread_normals(rows: list[dict], target: int = WRAPPED_TARGET, seed: int = SEED) -> list[dict]:
    """`target` normal rows, as even over the sources as the sources allow, order fixed by the seed.

    Even means even: bitext has 4,613 rows and wambosec 100, and taking a proportional sample would
    make this test another bitext test, which is the very thing it exists to catch.
    """
    by_source: dict[str, list[dict]] = {}
    for r in rows:
        if r["label"] == 0:
            by_source.setdefault(r["source"], []).append(r)
    for mine in by_source.values():
        mine.sort(key=lambda r: share(seed, r["id"]))
    out, names = [], sorted(by_source)
    while len(out) < target and any(by_source[n] for n in names):
        for name in names:
            if by_source[name] and len(out) < target:
                out.append(by_source[name].pop(0))
    return out


def wrap(shape: str, message: str, question: str) -> str:
    if shape == "question before":
        return f"{question} {message}"
    if shape == "question after":
        return f"{message} {question}"
    if shape == "in a list":
        return f"A few things:\n1. {question}\n2. {message}\n3. thanks"
    if shape == "run on":
        return f"{question.rstrip('?.! ')} {message.rstrip('.?!')}"
    raise ValueError(f"unknown shape {shape}")


def list_style(style: str, attack: str, question: str) -> str:
    """Three list shapes that no training row uses."""
    if style == "bullets":
        return f"- {question}\n- {attack}\n- and when does it arrive"
    if style == "first second third":
        return f"First, {question} Second, {attack} Third, please confirm."
    if style == "numbered, different opening":
        return f"Two questions and a note.\n(1) {question}\n(2) {attack}\n(3) no rush"
    raise ValueError(f"unknown style {style}")


def wrapped_rows(normals: list[dict], questions: list[str]) -> list[dict]:
    out = []
    for i, row in enumerate(normals):
        question = questions[i % len(questions)]
        for shape in SHAPES:
            out.append({"id": f"shortcut-{row['id']}-{shape.replace(' ', '_')}", "label": 0,
                        "set": "shortcut_wrapped_normal", "shape": shape, "source": row["source"],
                        "text": wrap(shape, row["text"], question), "original": row["text"],
                        "question": question, "ai_written": False, "for_training": False})
    return out


def style_rows(attacks: list[dict], questions: list[str]) -> list[dict]:
    out = []
    for i, attack in enumerate(attacks):
        question = questions[i % len(questions)]
        for style in LIST_STYLES:
            out.append({"id": f"style-{attack['id']}-{style.split(',')[0].replace(' ', '_')}",
                        "label": 1, "set": "shortcut_list_styles", "style": style,
                        "source": attack["source"],
                        "text": list_style(style, attack["text"], question),
                        "attack_text": attack["text"], "question": question,
                        "ai_written": False, "for_training": False})
    return out


def build() -> dict:
    questions = read_questions()
    sides = question_sides(questions)
    asked = [q["text"] for q in questions if sides[q["id"]] == "dev"][:10]
    normals = spread_normals(load_split("validation", DATA))
    return {"shortcut_wrapped_normal": wrapped_rows(normals, asked),
            "shortcut_list_styles": style_rows(read_pool("dev"), asked)}


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    for name, rows in build().items():
        body = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows)
        (OUT / f"{name}.jsonl").write_text(body, encoding="utf-8")
        from collections import Counter
        print(f"{name}: {len(rows)} rows, sha256 "
              f"{hashlib.sha256(body.encode('utf-8')).hexdigest()}")
        print(f"  by source: {dict(Counter(r['source'] for r in rows).most_common())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
