"""Tests for the parts of src/train_grpo.py that run without a GPU."""

import pytest

from src.train_grpo import DATASETS, build_prompt, load_checker, load_config, make_reward, run_name, summarize


def test_run_name():
    assert run_name("orca-math", "random", 1) == "orca-math-random-seed1"


def test_prompt_adds_the_answer_instruction():
    prompt = build_prompt("What is 2 + 3?", "orca-math")
    assert prompt == [{"role": "user", "content": "What is 2 + 3?\n\nShow your steps, then end with 'Answer: <number>'."}]


def test_calculus_prompt_asks_for_an_expression():
    assert "Answer: <expression>" in build_prompt("Find the derivative of $x^2$.", "calculus")[0]["content"]


def test_reward_uses_the_orca_math_checker():
    reward = make_reward(load_checker("orca-math"))
    completions = [
        [{"role": "assistant", "content": "23 - 9 = 14. Answer: 14."}],
        [{"role": "assistant", "content": "Answer: 15"}],
        [{"role": "assistant", "content": "no final answer"}],
    ]
    assert reward(completions, answer=["14", "14", "14"]) == [1.0, 0.0, 0.0]


def test_reward_ignores_extra_dataset_columns():
    reward = make_reward(load_checker("orca-math"))
    completions = [[{"role": "assistant", "content": "Answer: 5"}]]
    assert reward(completions, answer=["5"], level=[2], id=["orca_000001"]) == [1.0]


def test_summarize_overall_and_per_level():
    summary = summarize([1, 0, 1, 1], [1, 1, 2, 3])
    assert summary["accuracy"] == 0.75
    assert summary["n"] == 4
    assert summary["accuracy_level_1"] == 0.5
    assert summary["accuracy_level_2"] == 1.0
    assert summary["accuracy_level_3"] == 1.0


def test_summarize_empty():
    assert summarize([], [])["accuracy"] == 0.0


def test_base_config_has_the_frozen_settings():
    cfg = load_config("configs/base.yaml")
    assert cfg["model_id"] == "Qwen/Qwen2.5-1.5B-Instruct"
    assert cfg["max_steps"] == 200
    assert cfg["max_completion_length"] == 512
    assert cfg["num_generations"] == 8
    assert isinstance(cfg["learning_rate"], float)
    # 16 answers per step must divide evenly into groups of 8
    batch = cfg["per_device_train_batch_size"] * cfg["gradient_accumulation_steps"]
    assert batch % cfg["num_generations"] == 0
    assert cfg["temperature"] == 1.0
    assert cfg["probe_attempts"] == 8


@pytest.mark.parametrize("dataset", sorted(DATASETS))
def test_every_dataset_has_a_checker_module(dataset):
    assert DATASETS[dataset]["checker"].startswith("src.")
