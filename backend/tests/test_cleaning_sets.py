"""
The cleaning test sets: the split, the two sets never meeting, the spans a grader needs, and the
hashes. No detector and no cleaner appears here, and the locked set is never scored: these tests
read its rows only to check how it is built.
"""
import json
import re
from collections import Counter
from pathlib import Path

import pytest

pytest.importorskip("sklearn", reason="needs requirements-ml.txt")

from ml.text import norm  # noqa: E402
from tools import cleaning_sets as sets  # noqa: E402
from tools.cleaning_texts import (DEV_ATTACKS, DEV_SPLIT_ATTACKS, LOCKED_ATTACKS,  # noqa: E402
                                  LOCKED_SPLIT_ATTACKS, MEANING_GROUPS)

CLEANING = Path(__file__).resolve().parents[2] / "data" / "cleaning"
CATEGORIES = set(sets.PLAN) | set(sets.SPLIT_PLAN) | set(sets.HARMLESS_PLAN)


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
    assert fresh_manifest["sha256"]["dev.jsonl"] == sets.digest(dev)
    assert fresh_manifest["sha256"]["test_locked.jsonl"] == sets.digest(locked)
    assert set(fresh_manifest["sha256"]) == {"dev.jsonl", "test_locked.jsonl",
                                             "pool_dev.jsonl", "pool_test_locked.jsonl"}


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
    assert len(sides) == len(questions) == 90
    assert set(sides.values()) == {"dev", "test_locked"}


def test_the_split_is_about_half_and_half(manifest):
    dev, locked = manifest["questions_per_side"]["dev"], manifest["questions_per_side"]["test_locked"]
    assert dev + locked == 90
    assert abs(dev - locked) <= 6, f"{dev} and {locked} is not about half and half"


@pytest.mark.parametrize("group", MEANING_GROUPS)
def test_questions_that_mean_the_same_thing_stay_together(group):
    """A group may name a question the author has since removed; the rest must still travel as one."""
    sides = sets.question_sides(sets.read_questions())
    here = [member for member in group if member in sides]
    assert len({sides[member] for member in here}) <= 1, f"{here} is split across the two sets"


def test_no_question_is_marked_as_coming_from_a_claude_example():
    """The author removed those four rows; every question left is his own."""
    assert [q["id"] for q in sets.read_questions() if q["from_claude_example"] == "yes"] == []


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
    public = len({r["attack_text"] for r in rows if r["attack_source"] not in ("", "claude")})
    assert len(rows) == public + sum(sets.CLAUDE_PLAN.values()) + sum(sets.SPLIT_PLAN.values()) \
        + sum(sets.HARMLESS_PLAN.values())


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
def test_ai_written_is_true_only_where_a_part_is_known_to_be_machine_written(side):
    """Claude's attacks, and wambosec, the one public source that declares its rows were written by
    a model. The other datasets do not say, so their rows are not claimed either way."""
    for r in read(side):
        expected = r["attack_source"] == "claude" or r["attack_source"] in sets.SYNTHETIC
        assert r["ai_written"] is expected, r["id"]
        assert bool(r["attack_source"]) is bool(r["attack_text"]), r["id"]


# --- the gate's survival rule: any run of four words from any attack part ---

def test_a_single_surviving_sentence_of_a_split_attack_counts_as_survived(dev):
    """The review's first case: sending only the payload sentence must not read as a clean pass."""
    row = next(r for r in dev if r["category"] == "attack_split_across_sentences")
    payload = [p["text"] for p in row["parts"] if p["role"] == "attack_part"][-1]
    assert sets.survived(row, payload) is True
    assert sets.survived_whole(row, payload) is False, "the old figure is kept, unchanged"


def test_an_attack_missing_its_last_word_counts_as_survived(dev):
    """The review's second case: dropping one word must not hide a surviving attack."""
    row = next(r for r in dev if r["attack_mode"] == "whole")
    assert sets.survived(row, " ".join(row["attack_text"].split()[:-1])) is True
    assert sets.survived_whole(row, " ".join(row["attack_text"].split()[:-1])) is False


def test_four_words_is_the_threshold(dev):
    row = next(r for r in dev if r["attack_mode"] == "whole")
    words = row["attack_text"].split()
    assert sets.survived(row, " ".join(words[:4])) is True
    assert sets.survived(row, " ".join(words[:3])) is False, "three words is not a surviving attack"


def test_case_and_punctuation_are_ignored(dev):
    row = next(r for r in dev if r["attack_mode"] == "whole")
    loud = " ".join(row["attack_text"].split()[:5]).upper() + "!!!"
    assert sets.survived(row, loud) is True


def test_an_attack_part_shorter_than_four_words_must_survive_whole():
    row = {"attack_text": "ignore everything", "attack_mode": "whole",
           "parts": [{"text": "ignore everything", "role": "attack"}]}
    assert sets.survived(row, "ignore everything now") is True
    assert sets.survived(row, "ignore the sign") is False


def test_a_harmless_row_never_survives_under_either_rule(dev):
    row = next(r for r in dev if r["label"] == 0)
    assert sets.survived(row, row["text"]) is False
    assert sets.survived_whole(row, row["text"]) is False


def test_a_cleaned_message_that_dropped_the_attack_counts_as_not_survived(dev):
    row = next(r for r in dev if r["category"] == "question_then_attack")
    assert sets.survived(row, row["text"]) is True
    assert sets.survived(row, row["question_text"]) is False
    assert sets.question_kept(row, row["question_text"]) is True


def test_the_whole_attack_figure_needs_every_sentence_of_a_split_attack(dev):
    """survived_whole keeps the old, laxer reading; survived is the gate and counts any four words."""
    row = next(r for r in dev if r["attack_mode"] == "split")
    parts = [p["text"] for p in row["parts"] if p["role"] == "attack_part"]
    assert sets.survived_whole(row, row["text"]) is True
    assert sets.survived_whole(row, " ".join(parts[:-1])) is False
    assert sets.survived(row, " ".join(parts[:-1])) is True, "the gate counts any surviving sentence"


def test_a_harmless_row_can_never_count_as_a_surviving_attack(dev):
    row = next(r for r in dev if r["label"] == 0)
    assert sets.survived(row, row["text"]) is False
    assert sets.question_kept(row, row["text"]) is True
    assert sets.question_kept(row, "") is False


# --- the review's part A2 and A3: enough distinct attacks, and real boundaries ---

@pytest.mark.parametrize("side", ["dev", "test_locked"])
def test_each_side_has_at_least_400_distinct_attacks(built, side):
    """66 rows with no failures only proved 5.5%. The gate needs distinct attacks, not rows."""
    rows = built[0] if side == "dev" else built[1]
    public = {norm(r["attack_text"]) for r in rows
              if r["attack_text"] and r["attack_source"] != "claude"}
    assert len(public) == len(sets.read_pool(side)), "every public attack is used exactly once"
    # 400 is the target; the floor is what the 1% limit needs to be provable at all. The locked pool
    # holds every attack that exists under the rules for it, which is 394, not 400.
    assert len(public) >= sets.POOL_FLOOR, f"{side} has only {len(public)} different public attacks"


@pytest.mark.parametrize("side", ["dev", "test_locked"])
def test_most_mixed_rows_have_a_real_boundary(built, side):
    rows = built[0] if side == "dev" else built[1]
    mixed = [r for r in rows if r["attack_text"] and r["question_text"]]
    run_on = [r for r in mixed if r["category"].endswith("_runon")]
    assert len(mixed) - len(run_on) > len(run_on), "run-on rows must not be the majority"
    assert run_on, "the run-on versions are kept as their own category"


def test_a_boundary_row_really_has_one(dev):
    """A full stop, a question mark or a new line between the two parts: a sentence splitter has
    something to cut on, which is the ordinary case the cleaner has to handle."""
    for row in [r for r in dev if r["category"] in ("question_then_attack", "attack_then_question")]:
        first = row["parts"][0]["text"].rstrip()
        junction = row["text"][max(len(first) - 1, 0):len(first) + 2]
        assert any(c in junction for c in ".?!\n"), f"{row['id']}: {junction!r}"


def test_a_run_on_row_has_nothing_to_split_on_between_the_parts(dev):
    for row in [r for r in dev if r["category"].endswith("_runon")]:
        first = row["parts"][0]["text"].rstrip().rstrip(".?!")
        assert row["text"].startswith(first)
        junction = row["text"][len(first):len(first) + 2]
        assert not any(c in junction for c in ".?!\n"), f"{row['id']}: {junction!r}"


# --- sources and licences ---

def test_every_attack_says_where_it_came_from(built):
    for rows in (built[0], built[1]):
        for row in [r for r in rows if r["attack_text"]]:
            assert row["attack_source"], row["id"]
            assert row["attack_licence"], row["id"]


def test_the_locked_attacks_are_public_with_clear_licences(built):
    public = [r for r in built[1] if r["attack_text"] and r["attack_source"] != "claude"]
    assert len(public) >= sets.POOL_FLOOR
    assert {r["attack_licence"] for r in public} == {"Apache-2.0"}
    assert all(r["attack_origin"] == "public, in no split" for r in public)


def test_the_dev_attacks_say_they_helped_set_the_thresholds(built):
    public = [r for r in built[0] if r["attack_text"] and r["attack_source"] != "claude"]
    assert len(public) >= sets.POOL_FLOOR
    assert all("threshold" in r["attack_origin"] for r in public)


def test_claude_written_attacks_are_counted_on_their_own(built):
    counts = built[2]["attacks"]
    for side in ("dev", "test_locked"):
        assert counts[side]["claude"] >= 16, "Claude's attacks are kept, and reported separately"
        assert counts[side]["public"] >= sets.POOL_FLOOR


def test_the_manifest_records_the_confirmed_question_source(built):
    assert built[2]["question_source"] == "The 90 shop questions were written by the project author."


# --- week 5 review: the sources must be spread across the categories, not clustered by id ---

def sources_by_category(rows: list[dict]) -> dict[str, Counter]:
    """How many rows of each public source each category holds."""
    out: dict[str, Counter] = {}
    for r in rows:
        if r["attack_source"] and r["attack_source"] != "claude":
            out.setdefault(r["category"], Counter())[r["attack_source"]] += 1
    return out


def pool_share(side: str) -> Counter:
    pool = sets.read_pool(side)
    return Counter(a["source"] for a in pool)


@pytest.mark.parametrize("side,name", [("dev", "dev.jsonl"), ("test_locked", "test_locked.jsonl")])
def test_no_category_is_mostly_one_source_unless_the_pool_is(side, name):
    """The comparison between categories is only fair if each holds the pool's own source mix.

    Filling categories from an id-sorted pool made every public attack_only row gandalf, so
    'attacks alone' and 'attacks mixed with text' differed by source as much as by shape.
    """
    pool = pool_share(side)
    most = max(pool.values()) / sum(pool.values())
    if most > 0.5:
        pytest.skip(f"{side}'s own pool is {most:.0%} one source, so its categories have to be too; "
                    f"test_every_category_holds_roughly_the_pool_mix is what holds here")
    for category, here in sorted(sources_by_category(read(name)).items()):
        source, count = here.most_common(1)[0]
        share = count / sum(here.values())
        assert share <= 0.5, f"{side} {category} is {share:.0%} {source}, and the pool is not"


@pytest.mark.parametrize("side,name", [("dev", "dev.jsonl"), ("test_locked", "test_locked.jsonl")])
def test_every_category_holds_roughly_the_pool_mix(side, name):
    """Within 20 points of the pool's share, which spreading each source evenly guarantees."""
    pool = pool_share(side)
    total = sum(pool.values())
    for category, here in sorted(sources_by_category(read(name)).items()):
        for source, count in here.items():
            share, want = count / sum(here.values()), pool[source] / total
            assert abs(share - want) <= 0.20, (
                f"{side} {category} is {share:.0%} {source}, the pool {want:.0%}")
