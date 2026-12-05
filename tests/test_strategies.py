"""Tests for src/strategies.py. No GPU needed: probing uses a fake probe function."""

import pandas as pd
import pytest

from src.strategies import (
    STRATEGIES,
    problems_needed,
    select_by_probing,
    select_curriculum,
    select_problems,
    select_random,
)


def fake_data(per_level: int = 100) -> pd.DataFrame:
    """A small fake training split: per_level problems at each of levels 1, 2, 3."""
    rows = []
    for level in (1, 2, 3):
        for i in range(per_level):
            rows.append({"id": f"p{level}_{i:03d}", "question": f"q{level}_{i}", "answer": str(i), "level": level})
    return pd.DataFrame(rows)


def fake_probe(rows):
    """Pretend the model solved (number in the id) % 9 of 8 attempts: covers 0..8."""
    return [int(i.split("_")[1]) % 9 for i in rows["id"]], 8


def between_2_and_6(solved, attempts):
    return 2 <= solved <= 6


def test_a_200_step_run_trains_on_400_problems():
    assert problems_needed(200, 8, 2, 8) == 400
    assert problems_needed(10, 8, 2, 8) == 20


def test_all_four_strategies_are_listed():
    assert STRATEGIES == ["random", "curriculum", "filtering", "target"]


# ---- random ----

def test_random_picks_n_distinct_problems():
    picked = select_random(fake_data(), 40, seed=1)
    assert len(picked) == 40
    assert picked["id"].is_unique


def test_random_same_seed_same_problems_and_order():
    df = fake_data()
    assert select_random(df, 40, seed=1)["id"].tolist() == select_random(df, 40, seed=1)["id"].tolist()


def test_random_different_seed_different_problems():
    df = fake_data()
    assert select_random(df, 40, seed=1)["id"].tolist() != select_random(df, 40, seed=2)["id"].tolist()


# ---- curriculum (easy to hard) ----

def test_curriculum_goes_easy_to_hard():
    levels = select_curriculum(fake_data(), 30, seed=1)["level"].tolist()
    assert levels == sorted(levels)
    assert levels[0] == 1 and levels[-1] == 3


def test_curriculum_takes_an_equal_share_of_each_level():
    picked = select_curriculum(fake_data(), 30, seed=1)
    assert picked["level"].value_counts().to_dict() == {1: 10, 2: 10, 3: 10}


def test_curriculum_extra_problems_go_to_the_hardest_levels():
    picked = select_curriculum(fake_data(200), 400, seed=1)
    assert picked["level"].value_counts().sort_index().tolist() == [133, 133, 134]


def test_curriculum_same_seed_same_problems():
    df = fake_data()
    assert select_curriculum(df, 30, seed=3)["id"].tolist() == select_curriculum(df, 30, seed=3)["id"].tolist()


# ---- probing (shared by filtering and target) ----

def test_probing_keeps_only_problems_that_pass_the_rule():
    kept, info = select_by_probing(fake_data(), 20, seed=1, probe=fake_probe, keep=between_2_and_6,
                                   batch_size=8, max_candidates=1500)
    assert len(kept) == 20
    solved = [int(i.split("_")[1]) % 9 for i in kept["id"]]
    assert all(2 <= s <= 6 for s in solved)
    assert info["kept"] == 20


def test_probing_stops_once_it_has_enough():
    _, info = select_by_probing(fake_data(), 10, seed=1, probe=fake_probe, keep=between_2_and_6,
                                batch_size=8, max_candidates=1500)
    # about 5 in 9 problems pass, so far fewer than all 300 should be probed
    assert info["probed"] < 60
    assert info["probed"] % 8 == 0  # whole batches


def test_probing_reports_how_often_each_count_happened():
    _, info = select_by_probing(fake_data(), 10, seed=1, probe=fake_probe, keep=between_2_and_6,
                                batch_size=8, max_candidates=1500)
    assert len(info["solved_histogram"]) == 9  # 0..8 correct
    assert sum(info["solved_histogram"]) == info["probed"]
    assert info["attempts_per_problem"] == 8


def test_probing_respects_the_candidate_limit():
    kept, info = select_by_probing(fake_data(), 1000, seed=1, probe=fake_probe, keep=between_2_and_6,
                                   batch_size=8, max_candidates=50)
    assert info["probed"] == 50
    assert len(kept) < 1000


def test_probing_keeps_the_dataset_columns():
    kept, _ = select_by_probing(fake_data(), 5, seed=1, probe=fake_probe, keep=between_2_and_6,
                                batch_size=8, max_candidates=1500)
    assert list(kept.columns) == ["id", "question", "answer", "level"]


# ---- select_problems ----

@pytest.mark.parametrize("strategy", ["random", "curriculum"])
def test_select_problems_without_probing(strategy):
    picked, info = select_problems(strategy, fake_data(), 30, seed=1)
    assert len(picked) == 30
    assert info == {}


@pytest.mark.parametrize("strategy", ["filtering", "target"])
def test_probing_strategies_need_a_probe(strategy):
    with pytest.raises(ValueError):
        select_problems(strategy, fake_data(), 30, seed=1)


def test_unknown_strategy_is_an_error():
    with pytest.raises(ValueError):
        select_problems("hardest-first", fake_data(), 30, seed=1)
