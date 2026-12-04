"""Tests for src/make_splits.py, on a small fake dataset: 300 rows, 100 per level."""

import pandas as pd
import pytest

from src.make_splits import make_splits


@pytest.fixture
def fake_df():
    return pd.DataFrame({
        "id": [f"fake_{i:03d}" for i in range(300)],
        "question": [f"question {i}" for i in range(300)],
        "answer": [str(i) for i in range(300)],
        "level": [1, 2, 3] * 100,
    })


def test_sizes_are_as_requested(fake_df):
    train, val, test = make_splits(fake_df, n_test=30, n_val=30, n_train=150)
    assert (len(train), len(val), len(test)) == (150, 30, 30)


def test_n_train_none_uses_everything_left(fake_df):
    train, val, test = make_splits(fake_df, n_test=30, n_val=30)
    assert (len(train), len(val), len(test)) == (240, 30, 30)


@pytest.mark.parametrize("n_train", [150, None])
def test_no_id_in_two_splits(fake_df, n_train):
    train, val, test = make_splits(fake_df, n_test=30, n_val=30, n_train=n_train)
    ids = [set(split["id"]) for split in (train, val, test)]
    assert not ids[0] & ids[1]
    assert not ids[0] & ids[2]
    assert not ids[1] & ids[2]


def test_every_level_in_every_split_in_equal_shares(fake_df):
    for split in make_splits(fake_df, n_test=30, n_val=30, n_train=150):
        counts = split["level"].value_counts()
        assert set(counts.index) == {1, 2, 3}
        assert counts.max() - counts.min() <= 1  # stratified: same mix as the full data


def test_same_seed_gives_same_splits(fake_df):
    first = make_splits(fake_df, n_test=30, n_val=30, n_train=150, seed=42)
    second = make_splits(fake_df, n_test=30, n_val=30, n_train=150, seed=42)
    for a, b in zip(first, second):
        pd.testing.assert_frame_equal(a, b)


def test_different_seed_gives_different_test_set(fake_df):
    _, _, test_42 = make_splits(fake_df, n_test=30, n_val=30, seed=42)
    _, _, test_7 = make_splits(fake_df, n_test=30, n_val=30, seed=7)
    assert set(test_42["id"]) != set(test_7["id"])
