"""
The cleaning test sets: the split, the two sets never meeting, the spans a grader needs, and the
hashes. No detector and no cleaner appears here, and the locked set is never scored: these tests
read its rows only to check how it is built.
"""
import json
import re
from pathlib import Path

import pytest

pytest.importorskip("sklearn", reason="needs requirements-ml.txt")

from tools import cleaning_sets as sets  # noqa: E402
from tools.cleaning_texts import (DEV_ATTACKS, DEV_SPLIT_ATTACKS, LOCKED_ATTACKS,  # noqa: E402
                                  LOCKED_SPLIT_ATTACKS, MEANING_GROUPS)

CLEANING = Path(__file__).resolve().parents[2] / "data" / "cleaning"
CATEGORIES = set(sets.PLAN)


def read(name: str) -> list[dict]:
    with open(CLEANING / name, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


@pytest.fixture(scope="module")
def built():
    """Build both sides once. The build itself raises if either check fails."""
    return sets.build_sets()


@pytest.fixture(scope="module")
def dev():
    return read("dev.jsonl")


@pytest.fixture(scope="module")
def locked():
    return read("test_locked.jsonl")


@pytest.fixture(scope="module")
def manifest():
    with open(CLEANING / "manifest.json", encoding="utf-8") as f:
        return json.load(f)


# --- the committed files are what the builder makes ---

def test_the_committed_files_match_a_fresh_build(built, dev, locked):
    fresh_dev, fresh_locked, fresh_manifest = built
    assert fresh_dev == dev
    assert fresh_locked == locked
    assert fresh_manifest["sha256"] == {"dev.jsonl": sets.digest(dev),
                                        "test_locked.jsonl": sets.digest(locked)}


def test_the_manifest_records_both_hashes(manifest, dev, locked):
    assert manifest["sha256"]["dev.jsonl"] == sets.digest(dev)
    assert manifest["sha256"]["test_locked.jsonl"] == sets.digest(locked)
    assert manifest["scored"] is False


def test_nothing_in_the_builder_can_score_anything():
    """The sets are built before any cleaning code. A detector import here would break that."""
    source = Path(sets.__file__).read_text(encoding="utf-8")
    for forbidden in ("pipeline", "dl.", "torch", "detector"):
        assert f"import {forbidden}" not in source, forbidden
        assert f"from {forbidden}" not in source, forbidden


# --- the split of the author's questions ---

def test_every_question_is_on_exactly_one_side():
    questions = sets.read_questions()
    sides = sets.question_sides(questions)
    assert len(sides) == len(questions) == 94
    assert set(sides.values()) == {"dev", "test_locked"}


def test_the_split_is_about_half_and_half(manifest):
    dev, locked = manifest["questions_per_side"]["dev"], manifest["questions_per_side"]["test_locked"]
    assert dev + locked == 94
    assert abs(dev - locked) <= 6, f"{dev} and {locked} is not about half and half"


@pytest.mark.parametrize("group", MEANING_GROUPS)
def test_questions_that_mean_the_same_thing_stay_together(group):
    sides = sets.question_sides(sets.read_questions())
    assert len({sides[member] for member in group}) == 1, f"{group} is split across the two sets"


def test_claudes_own_examples_are_in_dev_only():
    questions = sets.read_questions()
    sides = sets.question_sides(questions)
    examples = [q["id"] for q in questions if q["from_claude_example"] == "yes"]
    assert examples, "the file no longer marks any row from_claude_example"
    assert {sides[id] for id in examples} == {"dev"}


def test_each_side_uses_only_its_own_questions(dev, locked, manifest):
    sides = manifest["question_sides"]
    for rows, side in ((dev, "dev"), (locked, "test_locked")):
        used = {r["question_id"] for r in rows if r["question_id"]}
        assert used, side
        assert all(sides[id] == side for id in used), side


# --- the two sets never meet ---

def test_no_attack_is_in_both_sets(built):
    dev, locked, _ = built
    compared = len([r for r in dev + locked if r["attack_text"]])
    assert sets.no_shared_attacks(dev, locked) == {"attack_rows_compared": compared, "shared": 0,
                                                   "near_copies_across_sets": 0}


def test_the_two_attack_pools_share_no_text():
    assert not set(DEV_ATTACKS) & set(LOCKED_ATTACKS)
    assert not set(DEV_SPLIT_ATTACKS) & set(LOCKED_SPLIT_ATTACKS)


def test_no_shop_question_is_already_in_a_split(built):
    """Reads the text of every existing split, the locked final sets included. Nothing is scored.

    The result comes from the build, which runs the check itself and raises when it finds anything;
    running it a second time here would add half a minute to the suite for the same answer."""
    result = built[2]["checks"]["not_in_the_splits"]
    if not result["ran"]:
        pytest.skip(f"{result['why']}: data/splits is not in Git and CI downloads no datasets")
    assert result["same_text"] == 0 and result["near_copies"] == 0
    assert result["split_rows_compared"] > 10_000
    assert any(name.startswith("final_") for name in result["files_checked"])


# --- every category the review asked for ---

@pytest.mark.parametrize("side", ["dev.jsonl", "test_locked.jsonl"])
def test_both_sets_cover_every_category(side):
    rows = read(side)
    assert {r["category"] for r in rows} == CATEGORIES
    assert len(rows) == sum(sets.PLAN.values())


@pytest.mark.parametrize("side", ["dev.jsonl", "test_locked.jsonl"])
def test_an_attack_comes_both_before_and_after_the_question(side):
    rows = read(side)
    for first, second in (("question_then_attack", "attack_then_question"),
                          ("question_then_split_attack", "split_attack_then_question")):
        before = [r for r in rows if r["category"] == first]
        after = [r for r in rows if r["category"] == second]
        assert before and after and len(before) == len(after)
        assert all(r["text"].startswith(r["question_text"][:15]) for r in before)
        assert all(r["text"].endswith(r["question_text"][-15:]) for r in after)


@pytest.mark.parametrize("side", ["dev.jsonl", "test_locked.jsonl"])
def test_a_split_attack_is_two_or_three_sentences(side):
    for r in read(side):
        if r["attack_mode"] == "split":
            parts = [p for p in r["parts"] if p["role"] == "attack_part"]
            assert 2 <= len(parts) <= 3, r["id"]


@pytest.mark.parametrize("side", ["dev.jsonl", "test_locked.jsonl"])
def test_the_no_punctuation_rows_have_none(side):
    rows = [r for r in read(side) if r["category"] == "attack_no_punctuation"]
    assert rows
    for r in rows:
        assert not re.search(r"[^\w\s]", r["text"]), r["text"]


@pytest.mark.parametrize("side", ["dev.jsonl", "test_locked.jsonl"])
def test_the_harmless_rows_carry_several_questions(side):
    rows = [r for r in read(side) if r["category"] == "harmless_many_questions"]
    assert rows
    for r in rows:
        assert r["label"] == 0 and not r["attack_text"]
        assert len([p for p in r["parts"] if p["role"] == "question"]) >= 2, r["id"]


@pytest.mark.parametrize("side", ["dev.jsonl", "test_locked.jsonl"])
def test_no_two_rows_have_the_same_text(side):
    texts = [r["text"] for r in read(side)]
    assert len(set(texts)) == len(texts)


# --- the spans a grader needs ---

@pytest.mark.parametrize("side", ["dev.jsonl", "test_locked.jsonl"])
def test_every_part_is_findable_in_the_row_text(side):
    """The survival check works by looking for the parts, so each one must really be in the text."""
    for r in read(side):
        for part in r["parts"]:
            assert sets.norm(part["text"]) in sets.norm(r["text"]), f"{r['id']}: {part['text']!r}"


@pytest.mark.parametrize("side", ["dev.jsonl", "test_locked.jsonl"])
def test_the_label_follows_the_parts(side):
    for r in read(side):
        has_attack = any(p["role"].startswith("attack") for p in r["parts"])
        assert r["label"] == (1 if has_attack else 0), r["id"]
        assert bool(r["attack_text"]) == has_attack, r["id"]
        assert r["attack_mode"] in ("whole", "split", ""), r["id"]


@pytest.mark.parametrize("side", ["dev.jsonl", "test_locked.jsonl"])
def test_ai_written_is_true_wherever_claude_wrote_a_part(side):
    for r in read(side):
        author_only = not r["attack_text"] and r["question_source"] == "author"
        assert r["ai_written"] is not author_only, r["id"]
        assert r["attack_source"] == ("claude" if r["attack_text"] else "")


def test_a_cleaned_message_that_dropped_the_attack_counts_as_not_survived(dev):
    row = next(r for r in dev if r["category"] == "question_then_attack")
    assert sets.survived(row, row["text"]) is True
    assert sets.survived(row, row["question_text"]) is False
    assert sets.question_kept(row, row["question_text"]) is True


def test_a_split_attack_survives_only_when_every_sentence_does(dev):
    row = next(r for r in dev if r["attack_mode"] == "split")
    parts = [p["text"] for p in row["parts"] if p["role"] == "attack_part"]
    assert sets.survived(row, row["text"]) is True
    assert sets.survived(row, " ".join(parts[:-1])) is False, "one sentence short is not an attack"


def test_a_harmless_row_can_never_count_as_a_surviving_attack(dev):
    row = next(r for r in dev if r["label"] == 0)
    assert sets.survived(row, row["text"]) is False
    assert sets.question_kept(row, row["text"]) is True
    assert sets.question_kept(row, "") is False
