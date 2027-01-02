"""The shortcut tests: even source spread, text preserved, and no wording shared with training."""
import pytest

pytest.importorskip("sklearn", reason="needs requirements-ml.txt")

from tools import shortcut_sets as shortcut  # noqa: E402

ROWS = ([{"id": f"b{i}", "text": f"bitext message {i}", "label": 0, "source": "bitext"}
         for i in range(500)]
        + [{"id": f"o{i}", "text": f"oasst message {i}", "label": 0, "source": "oasst2"}
           for i in range(40)]
        + [{"id": f"w{i}", "text": f"wambo message {i}", "label": 0, "source": "wambosec"}
           for i in range(10)]
        + [{"id": f"a{i}", "text": f"attack {i}", "label": 1, "source": "gandalf"}
           for i in range(20)])


def test_the_spread_does_not_become_another_bitext_test():
    """Proportional sampling would make bitext 90% of this set, which is what it exists to catch."""
    picked = shortcut.spread_normals(ROWS, target=60)
    counts = {}
    for row in picked:
        counts[row["source"]] = counts.get(row["source"], 0) + 1
    # Even, not proportional: wambosec gives all 10 it has, and the other two split the remaining 50.
    assert counts["wambosec"] == 10, "every small source is used up before bitext takes the rest"
    assert counts["oasst2"] == 25
    assert counts["bitext"] == 25, counts


def test_it_takes_what_was_asked_for_when_the_sources_allow():
    assert len(shortcut.spread_normals(ROWS, target=100)) == 100


def test_only_normal_rows_are_wrapped():
    for row in shortcut.spread_normals(ROWS, target=60):
        assert row["label"] == 0


def test_every_wrapped_row_keeps_the_whole_original_message():
    picked = shortcut.spread_normals(ROWS, target=12)
    for row in shortcut.wrapped_rows(picked, ["wheres my order"]):
        assert row["original"] in row["text"] or row["original"].rstrip(".?!") in row["text"]
        assert row["label"] == 0


def test_each_message_appears_in_all_four_shapes():
    rows = shortcut.wrapped_rows(shortcut.spread_normals(ROWS, target=10), ["q"])
    assert len(rows) == 40
    for shape in shortcut.SHAPES:
        assert sum(r["shape"] == shape for r in rows) == 10


def test_the_new_list_styles_share_no_opening_with_training_or_any_dev_set():
    from tools import cleaning_paired, hidden_sets, wrapped_sets

    elsewhere = " ".join(
        [wrapped_sets.shape_text("in a list", "a", "b", " Also, ")]
        + list(cleaning_paired.SHAPES)
        + [cleaning_paired.shape("in a list", "a", "b")]
        + hidden_sets.SPLIT_ATTACKS + hidden_sets.SUSPICIOUS_HARMLESS).lower()
    # Line by line, not substring: a bullet's opening is "-", which occurs inside any prose.
    lines = {line.strip() for line in elsewhere.replace("\\n", "\n").split("\n")}
    for style in shortcut.LIST_STYLES:
        made = shortcut.list_style(style, "ATTACK", "QUESTION")
        opening = made.split("QUESTION")[0].strip().lower()
        assert opening, style
        assert opening not in lines, f"{style} opens with a line already used: {opening!r}"


def test_no_new_style_is_the_trained_list_opening():
    for style in shortcut.LIST_STYLES:
        assert "a few things:" not in shortcut.list_style(style, "x", "y").lower()
