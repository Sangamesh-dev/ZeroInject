"""The retrain runner's choices: which amount wins, and that the median is reported, not the best."""
import pytest

pytest.importorskip("sklearn", reason="needs requirements-ml.txt")

from tools import retrain  # noqa: E402


def entry(fraction, precision, stage="amounts", seed=0):
    return {"stage": stage, "fraction": fraction, "seed": seed, "run": f"r{fraction}-{seed}",
            "history": {"dev_average_precision": precision}}


def test_the_amount_with_the_higher_wrapped_dev_precision_wins():
    chosen = retrain.winner([entry(0.2, 0.91), entry(0.4, 0.93)])
    assert chosen["fraction"] == 0.4


def test_seed_runs_never_decide_the_amount():
    """The choice is seed 0 on the dev split, as the plan says; later seeds cannot reopen it."""
    chosen = retrain.winner([entry(0.2, 0.91), entry(0.4, 0.90),
                             entry(0.4, 0.99, stage="seeds", seed=1)])
    assert chosen["fraction"] == 0.2


def test_the_median_seed_is_reported_not_the_best():
    mine = [entry(0.4, 0.90), entry(0.4, 0.97, "seeds", 1), entry(0.4, 0.93, "seeds", 2)]
    assert retrain.median_of(mine, "dev_average_precision") == 0.93


def test_with_no_amount_run_it_refuses_rather_than_guessing():
    with pytest.raises(SystemExit):
        retrain.winner([entry(0.4, 0.9, stage="seeds", seed=1)])
