"""Tests for the filtering and target-difficulty keep rules, and both strategies end to end."""

import pytest

from src.strategies import keep_filtering, keep_target, select_problems
from tests.test_strategies import fake_data, fake_probe


@pytest.mark.parametrize("solved, attempts, expected", [
    (0, 8, False), (1, 8, True), (4, 8, True), (7, 8, True), (8, 8, False),
    (0, 4, False), (2, 4, True), (4, 4, False),
])
def test_keep_filtering(solved, attempts, expected):
    assert keep_filtering(solved, attempts) is expected


@pytest.mark.parametrize("solved, attempts, expected", [
    (0, 8, False), (2, 8, False), (3, 8, True), (4, 8, True), (5, 8, True), (6, 8, False), (8, 8, False),
    (1, 4, False), (2, 4, True), (3, 10, True), (7, 10, True),
])
def test_keep_target(solved, attempts, expected):
    assert keep_target(solved, attempts) is expected


def solved_count(problem_id):
    """How many attempts fake_probe says were correct for this problem."""
    return int(problem_id.split("_")[1]) % 9


def test_filtering_end_to_end():
    kept, info = select_problems("filtering", fake_data(), 30, seed=1, probe=fake_probe)
    assert len(kept) == 30
    assert all(1 <= solved_count(i) <= 7 for i in kept["id"])
    assert info["probed"] >= 30


def test_target_end_to_end():
    kept, info = select_problems("target", fake_data(), 30, seed=1, probe=fake_probe)
    assert len(kept) == 30
    assert all(solved_count(i) in (3, 4, 5) for i in kept["id"])
    assert info["probed"] >= 30
