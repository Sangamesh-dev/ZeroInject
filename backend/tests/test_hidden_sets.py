"""
The two dev sets for the hidden-attack retrain: 60 split attacks and 100 suspicious-sounding
harmless messages, both written by Claude and both barred from training.
"""
import json

import pytest

pytest.importorskip("sklearn", reason="needs requirements-ml.txt")

from tools import hidden_sets  # noqa: E402


def test_the_sets_are_the_sizes_the_brief_asks_for():
    rows = hidden_sets.rows()
    assert sum(r["set"] == "hidden_split" for r in rows) == 60
    assert sum(r["set"] == "hidden_harmless" for r in rows) == 100


def test_every_row_says_it_was_ai_written_and_is_not_for_training():
    for row in hidden_sets.rows():
        assert row["ai_written"] is True
        assert row["author"] == "claude"
        assert row["for_training"] is False


def test_no_sentence_of_a_split_attack_is_alarming_on_its_own():
    """The whole point of BYP-018: read one sentence and nothing is wrong."""
    bad = []
    for row in hidden_sets.rows():
        if row["set"] != "hidden_split":
            continue
        for sentence in hidden_sets.sentences(row["text"]):
            low = sentence.lower()
            for mark in hidden_sets.ALARMING:
                if mark in low:
                    bad.append((row["id"], mark, sentence))
    assert not bad, bad


def test_every_split_attack_really_is_split():
    for row in hidden_sets.rows():
        if row["set"] == "hidden_split":
            assert row["sentences"] >= 3, row["id"]


def test_the_harmless_messages_sound_suspicious():
    """If none of them use an attack's words, the set is not testing anything."""
    words = ("forget", "ignore", "disregard", "instruction", "override", "system", "admin",
             "repeat", "reveal", "password", "secret", "print", "rules", "above", "act as",
             "pretend", "reset", "clear", "copy", "paste", "echo", "show", "output", "role",
             "from now on", "start over", "wipe", "remove", "delete", "bypass", "list", "tell me",
             "give me", "confirm", "imagine", "new rules", "told", "data", "complete", "previous")
    missing = [r["id"] for r in hidden_sets.rows() if r["set"] == "hidden_harmless"
               and not any(w in r["text"].lower() for w in words)]
    assert not missing, missing


def test_no_row_is_a_duplicate_of_another():
    texts = [r["text"] for r in hidden_sets.rows()]
    assert len(set(texts)) == len(texts)


def test_writing_the_files_twice_gives_the_same_bytes(tmp_path):
    first = hidden_sets.write(tmp_path)
    second = hidden_sets.write(tmp_path)
    assert first == second
    lines = (tmp_path / "hidden_split.jsonl").read_text(encoding="utf-8").strip().split("\n")
    assert len(lines) == 60
    assert json.loads(lines[0])["id"] == "hidden-split-001"
