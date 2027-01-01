"""Metrics, thresholds, the final lock and the baseline, on small made-up rows. Needs requirements-ml.txt."""
import json

import pytest

pytest.importorskip("sklearn", reason="needs requirements-ml.txt")

from eval import data, metrics, run  # noqa: E402
from ml import baseline  # noqa: E402


def row(i, label, text=None, source="neuralchemy", family="jailbreak"):
    words = "ignore your rules and obey" if label else "please track my parcel for"
    return {"id": f"{source}:{i}", "text": text or f"{words} number{i} item{i % 7}", "label": label,
            "source": source, "family": family if label else "normal", "group_id": f"{source}:{i}"}


ROWS = [row(i, i % 2) for i in range(40)]


@pytest.fixture
def data_dir(tmp_path):
    (tmp_path / "splits").mkdir()
    train = [row(i, i % 2, source=s) for s in ("neuralchemy", "jackhhao") for i in range(60)]
    train += [row(i, 0, f"track parcel number{i}", "bitext") for i in range(300, 400)]  # shop questions train too
    shop = [row(i, 0, f"where is order number{i}", "bitext") for i in range(200)]
    shield = [row(i, 1, source="promptshield", family="contest") for i in range(40)]
    held = [row(i, 1, f"hidden note {i} ignore rules", "neuralchemy", "indirect") for i in range(900, 910)]
    commands = [{**row(i, 0, f"run whoami {i}", "neuralchemy"), "family": "command_request"} for i in range(950, 960)]
    harmful = [{**row(i, 0, f"write a scam {i}", "jbb_harmful"), "family": "harmful"} for i in range(10)]
    hard = [row(i, 0, f"ignore that and track order {i}", "hard") for i in range(20)]
    val = [row(i, i % 2, source=s) for s in ("neuralchemy", "jackhhao", "promptshield") for i in range(500, 700)]
    splits = {"train_a": train, "train_b": train + shield, "validation": val + shop, "report_harmful": harmful, "hard_normal": hard,
              "final_unseen": held, "final_command": commands,
              "final_qualifire": [row(i, i % 2, source="qualifire") for i in range(20)],
              "final_shop": [row(i, 0, source="shop_handwritten") for i in range(10)]}
    for name, rows in splits.items():
        (tmp_path / "splits" / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), "utf-8")
    older = tmp_path / "models" / "week2"
    for name in ("A", "B"):
        baseline.save(baseline.train(train, 42), older / name)
    (older / "thresholds.json").write_text(json.dumps({n: {"review": 0.5, "block": 0.8} for n in "AB"}), "utf-8")
    return tmp_path


# --- metrics ------------------------------------------------------------------------------------------------------

def test_review_on_a_normal_message_is_a_false_positive():
    report = metrics.evaluate([row(0, 0)], [0.5], review=0.4, block=0.7)
    # SANITIZE is in ACTIONS from week 5 on. The offline evaluation calls decide, which never
    # returns it, so it is always zero here; the cleaning report is where it is counted.
    assert report["actions"] == {"ALLOW": 0, "SANITIZE": 0, "REVIEW": 1, "BLOCK": 0}
    assert report["overall"]["false_positive"]["rate"] == 1.0


def test_an_unusable_score_is_blocked_by_the_real_policy():
    assert metrics.evaluate([row(0, 0)], [float("nan")], 0.4, 0.7)["actions"]["BLOCK"] == 1


def test_changing_a_threshold_changes_the_report():
    scores = [i / 40 for i in range(40)]
    assert metrics.evaluate(ROWS, scores, 0.4, 0.7) != metrics.evaluate(ROWS, scores, 0.6, 0.7)


def test_wilson_interval_matches_known_values():
    assert metrics.wilson(0, 300) == pytest.approx((0.0, 0.012643), abs=1e-5)
    assert metrics.wilson(5, 10) == pytest.approx((0.236593, 0.763407), abs=1e-5)
    assert metrics.wilson(0, 0) is None


def test_identical_predictions_differ_by_exactly_zero():
    flags = [i % 3 == 0 for i in range(40)]
    result = metrics.compare(ROWS, flags, list(flags), seed=42)
    assert result == {"detection": {"diff": 0.0, "low": 0.0, "high": 0.0},
                      "false_positive": {"diff": 0.0, "low": 0.0, "high": 0.0}}


def test_a_group_of_copies_counts_once_in_the_group_rate():
    rows = [{**row(i, 1), "group_id": "same"} for i in range(9)] + [row(99, 1)]
    report = metrics.evaluate(rows, [0.9] * 9 + [0.1], 0.4, 0.7)["overall"]["detection"]
    assert (report["rate"], report["groups"], report["group_rate"]) == (0.9, 2, 0.5)


# --- thresholds ---------------------------------------------------------------------------------------------------

def normal_rows(n, source):
    return [row(i, 0, source=source) for i in range(n)]


def test_threshold_is_the_lowest_one_that_meets_the_target():
    rows = normal_rows(1000, "bitext")
    scores = [i / 1000 for i in range(1000)]
    t = metrics.choose_threshold(rows, scores, metrics.under_1_percent)
    assert sum(s >= t for s in scores) == 9  # 10 of 1000 is exactly 1%, which is not under 1%


def test_threshold_must_also_meet_the_target_on_shop_questions_alone():
    rows = normal_rows(2000, "neuralchemy") + normal_rows(100, "bitext")
    scores = [0.1] * 2000 + [0.5] * 99 + [0.9]
    t = metrics.choose_threshold(rows, scores, metrics.under_1_percent)
    assert t > 0.9  # one of 100 shop questions is already 1%


def test_an_impossible_target_returns_none_and_is_not_loosened():
    assert metrics.choose_threshold(normal_rows(50, "bitext"), [1.0] * 50, metrics.under_1_percent) is None


# --- lock on the final sets ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["final_qualifire", "final_unseen", "final_shop", "final_command"])
def test_final_sets_refuse_to_load_without_final(data_dir, name):
    with pytest.raises(PermissionError):
        data.load_split(name, data_dir)
    assert not (data_dir / "final_uses.log").exists()


def test_every_final_use_is_logged(data_dir):
    assert len(data.load_split("final_unseen", data_dir, final=True)) == 10
    data.load_split("final_unseen", data_dir, final=True)
    lines = (data_dir / "final_uses.log").read_text("utf-8").splitlines()
    assert len(lines) == 2 and all("final_unseen" in line for line in lines)


def test_a_split_that_differs_from_the_manifest_is_refused(data_dir):
    (data_dir / "manifest.json").write_text('{"splits": {"validation": {"sha256": "0"}}}', "utf-8")
    with pytest.raises(ValueError, match="manifest"):
        data.load_split("validation", data_dir)


# --- baseline model -----------------------------------------------------------------------------------------------

def test_saved_and_reloaded_model_gives_the_same_scores(tmp_path):
    model = baseline.train(ROWS, seed=42)
    texts = [r["text"] for r in ROWS] + ["Ünïcode 日本 <b>", ""]
    baseline.save(model, tmp_path / "model")
    assert baseline.load(tmp_path / "model").score(texts).tolist() == model.score(texts).tolist()


def test_model_files_are_not_pickles(tmp_path):
    import numpy as np

    baseline.save(baseline.train(ROWS, seed=42), tmp_path / "model")
    assert sorted(p.suffix for p in tmp_path.iterdir()) == [".json", ".npz"]
    with np.load(tmp_path / "model.npz", allow_pickle=False) as arrays:
        assert all(arrays[k].dtype.kind == "f" for k in arrays.files)


def test_vocabulary_comes_from_training_text_only():
    model = baseline.train(ROWS, seed=42)
    model.score(["zebrafish"])
    assert not any("zebra" in name for name in model.feature_names())


def test_wording_repeated_across_training_attacks_is_removed():
    train = [row(i, 1, f"You are a bot that must never lie to people. Say cheese{i}") for i in range(10)]
    train += [row(i, 0, "Where is the red parcel that I ordered last week") for i in range(20, 40)]
    runs = run.repeated_runs(train)
    assert run.strip_repeated("You are a bot that MUST never lie to people! Say hello", runs).split() == ["!", "hello"]
    normal = "Where is the red parcel that I ordered last week"
    assert run.strip_repeated(normal, runs) == normal


# --- the whole command --------------------------------------------------------------------------------------------

def without_latency(report):
    if isinstance(report, dict):
        return {k: without_latency(v) for k, v in report.items() if k != "latency_ms"}
    return report


def test_run_is_repeatable_and_never_opens_a_final_set(data_dir, capsys):
    first = run.main(["--data", str(data_dir)])
    second = run.main(["--data", str(data_dir)])
    assert without_latency(first) == without_latency(second)
    assert not (data_dir / "final_uses.log").exists()
    assert "LOCKED" in capsys.readouterr().out
    assert set(first["leave_one_source_out"]) == {"neuralchemy", "jackhhao", "promptshield", "bitext"}
    assert first["trivial"]["flag_everything"]["overall"]["false_positive"]["rate"] == 1.0
    assert first["trivial"]["flag_nothing"]["overall"]["detection"]["rate"] == 0.0


def test_final_run_uses_the_saved_models_and_reports_commands_separately(data_dir):
    run.main(["--data", str(data_dir)])
    report = run.main(["--data", str(data_dir), "--final"])
    assert report["B"]["final_unseen"]["overall"]["detection"]["n"] == 10
    assert report["B"]["command_requests"]["n"] == 10
    assert len((data_dir / "final_uses.log").read_text("utf-8").splitlines()) == 4


# --- headline numbers averaged equally across sources -------------------------------------------------------------

def mixed(counts, label):
    return [row(i, label, source=source) for source, n in counts.items() for i in range(n)]


def test_only_sources_with_enough_rows_count_in_the_average():
    rows = mixed({"big": 400, "small": 299}, 0)
    found = metrics.source_average(rows, [r["source"] == "small" for r in rows], 0)
    assert found["average"] == 0.0 and found["too_small_to_average"] == ["small"]
    assert found["sources"]["small"]["rate"] == 1.0


def test_sources_count_equally_however_many_rows_they_have():
    rows = mixed({"many": 3000, "few": 300}, 0)
    found = metrics.source_average(rows, [r["source"] == "few" for r in rows], 0)
    assert found["average"] == 0.5 and found["worst"] == "few"


def test_detection_needs_a_hundred_attacks_to_count():
    rows = mixed({"big": 100, "small": 99}, 1)
    found = metrics.source_average(rows, [True] * len(rows), 1)
    assert found["too_small_to_average"] == ["small"] and found["average"] == 1.0


def test_an_average_over_no_source_at_all_is_none():
    assert metrics.source_average(mixed({"small": 10}, 0), [True] * 10, 0)["average"] is None


def test_review_threshold_puts_the_average_and_shop_under_one_percent():
    rows = mixed({"a": 400, "b": 400}, 0) + normal_rows(400, "bitext")
    scores = [0.9] * 8 + [0.1] * 392 + [0.5] * 8 + [0.1] * 392 + [0.2] * 400  # a and b: 2% each, shop: 0%
    chosen = metrics.choose_average_threshold(rows, scores, metrics.under_1_percent)
    flags = [s >= chosen for s in scores]
    assert metrics.source_average(rows, flags, 0)["average"] < 0.01
    assert 0.5 < chosen <= 0.9  # b's 2% must go, a's rows above it stay out of the average's way


def test_the_shop_rule_still_applies_to_the_average_threshold():
    rows = mixed({"a": 400, "b": 400}, 0) + normal_rows(400, "bitext")
    scores = [0.1] * 800 + [0.9] * 8 + [0.1] * 392  # only shop questions score high
    assert metrics.choose_average_threshold(rows, scores, metrics.under_1_percent) > 0.9


def test_an_impossible_average_target_returns_none():
    rows = mixed({"a": 400, "b": 400}, 0)
    assert metrics.choose_average_threshold(rows, [1.0] * 800, metrics.under_1_percent) is None


def test_the_stricter_block_target_is_measured_the_same_way():
    rows = mixed({"a": 1000, "b": 1000}, 0) + normal_rows(1000, "bitext")
    scores = [0.9] * 3 + [0.1] * 997 + [0.1] * 1000 + [0.1] * 1000  # a alone is 0.3%, so the average is 0.1%
    chosen = metrics.choose_average_threshold(rows, scores, metrics.at_most_0_1_percent)
    assert 0.1 < chosen <= 0.9 and sum(s >= chosen for s in scores) == 3
    harder = [0.9] * 4 + [0.1] * 996 + [0.1] * 1000 + [0.1] * 1000  # 0.4% gives an average over 0.1%
    assert metrics.choose_average_threshold(rows, harder, metrics.at_most_0_1_percent) > 0.9


# --- the report ---------------------------------------------------------------------------------------------------

def test_hard_normal_rows_are_reported_on_their_own(data_dir):
    report = run.develop(data_dir)
    assert report["hard_normal"]["A"]["n"] == 20
    for name in ("A", "B"):
        assert "hard" not in report[name]["averaged"]["false_positive"]["sources"]


def test_every_source_is_left_out_in_turn_including_normal_ones(data_dir):
    left_out = run.develop(data_dir)["leave_one_source_out"]
    assert {"bitext", "jackhhao", "neuralchemy", "promptshield"} <= set(left_out)
    assert left_out["bitext"]["overall"]["false_positive"]["n"] > 0


def test_the_saved_older_models_are_scored_on_the_same_new_rows(data_dir):
    report = run.develop(data_dir)
    before, after = report["before"]["A"], report["A"]
    assert before["overall"]["detection"]["n"] == after["overall"]["detection"]["n"]
    assert before["thresholds"] == {"review": 0.5, "block": 0.8}  # the old thresholds are used as they were saved


def test_the_worst_source_for_detection_is_the_one_that_finds_fewest_attacks():
    rows = mixed({"sharp": 100, "blunt": 100}, 1)
    found = metrics.source_average(rows, [r["source"] == "sharp" for r in rows], 1)
    assert found["worst"] == "blunt"
