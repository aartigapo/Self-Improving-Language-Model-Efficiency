"""Tests for src/analyze.py, on fake results files."""

import json
import os

import pytest

from src.analyze import (
    answers_generated,
    bootstrap_ci,
    gpu_hours_to_target,
    load_runs,
    steps_to_target,
    summarize_runs,
    target_accuracy,
)


def fake_run(dataset="orca-math", strategy="random", seed=1, accs=(0.40, 0.50, 0.55, 0.58, 0.60),
             start_hours=0.0, probed=0, status="complete"):
    curve = [{"step": 50 * i, "gpu_hours": start_hours + 0.75 * i, "accuracy": a,
              "accuracy_level_1": a + 0.1, "accuracy_level_2": a, "accuracy_level_3": a - 0.1}
             for i, a in enumerate(accs)]
    selection = {"n_selected": 400, "n_needed": 400, "probe_gpu_hours": start_hours}
    if probed:
        selection.update({"probed": probed, "kept": 400, "attempts_per_problem": 8})
    return {
        "run_name": f"{dataset}-{strategy}-seed{seed}", "dataset": dataset, "strategy": strategy,
        "seed": seed, "max_steps": 200, "status": status, "selection": selection, "curve": curve,
        "final_test": {"accuracy": accs[-1], "n": 1000, "accuracy_level_1": 0.7,
                       "accuracy_level_2": 0.6, "accuracy_level_3": 0.5},
        "gpu_hours": curve[-1]["gpu_hours"],
    }


def write(folder, run):
    with open(os.path.join(folder, f"{run['run_name']}.json"), "w") as f:
        json.dump(run, f)


def test_load_runs_skips_test_and_unfinished_runs(tmp_path):
    write(tmp_path, fake_run())
    test_run = fake_run(seed=2)
    test_run["run_name"] += "-test10"
    write(tmp_path, test_run)
    write(tmp_path, fake_run(seed=3, status="in_progress"))
    runs = load_runs(str(tmp_path))
    assert [r["run_name"] for r in runs] == ["orca-math-random-seed1"]


def test_target_is_90_percent_of_random_improvement():
    runs = [fake_run(accs=(0.40, 0.60)), fake_run(seed=2, accs=(0.40, 0.60))]
    assert target_accuracy(runs, "orca-math", 0.9) == pytest.approx(0.58)


def test_target_without_improvement_uses_end_accuracy():
    assert target_accuracy([fake_run(accs=(0.5, 0.45))], "orca-math") == pytest.approx(0.45)


def test_gpu_hours_to_target_interpolates():
    curve = [{"step": 0, "gpu_hours": 1.0, "accuracy": 0.50}, {"step": 50, "gpu_hours": 2.0, "accuracy": 0.60}]
    assert gpu_hours_to_target(curve, 0.55) == pytest.approx(1.5)
    assert steps_to_target(curve, 0.55) == pytest.approx(25)


def test_gpu_hours_to_target_first_point_and_never():
    curve = [{"step": 0, "gpu_hours": 0.4, "accuracy": 0.7}, {"step": 50, "gpu_hours": 1.0, "accuracy": 0.8}]
    assert gpu_hours_to_target(curve, 0.6) == 0.4
    assert gpu_hours_to_target(curve, 0.9) is None


def test_bootstrap_ci():
    assert bootstrap_ci([2, 2, 2]) == (2, 2, 2)
    assert bootstrap_ci([3.5]) == (3.5, 3.5, 3.5)
    assert bootstrap_ci([]) == (None, None, None)
    mean, low, high = bootstrap_ci([1.0, 2.0, 4.0])
    assert low <= mean <= high


def test_answers_generated():
    assert answers_generated(fake_run()) == 3200
    assert answers_generated(fake_run(strategy="filtering", probed=600)) == 3200 + 600 * 8


def test_summary_counts_unreached_runs_and_savings():
    runs = [fake_run(seed=s) for s in (1, 2, 3)]
    # filtering reaches the target faster in 2 seeds, never in the third
    runs += [fake_run(strategy="filtering", seed=s, accs=(0.40, 0.59, 0.60, 0.60, 0.60), probed=600)
             for s in (1, 2)]
    runs.append(fake_run(strategy="filtering", seed=3, accs=(0.40, 0.45, 0.46, 0.47, 0.48), probed=600))
    table = summarize_runs(runs).set_index("strategy")
    assert table.loc["random", "reached"] == "3/3"
    assert table.loc["filtering", "reached"] == "2/3"
    assert table.loc["random", "savings_vs_random_pct"] == pytest.approx(0)
    assert table.loc["filtering", "savings_vs_random_pct"] > 0


def test_end_to_end_24_runs(tmp_path):
    from src.analyze import make_figures

    runs = []
    for dataset in ("orca-math", "calculus"):
        for i, strategy in enumerate(("random", "curriculum", "filtering", "target")):
            for seed in (1, 2, 3):
                accs = tuple(0.40 + (0.05 + 0.01 * i) * k for k in range(5))
                runs.append(fake_run(dataset, strategy, seed, accs,
                                     start_hours=0.5 if strategy in ("filtering", "target") else 0.0,
                                     probed=700 if strategy in ("filtering", "target") else 0))
    for run in runs:
        write(tmp_path, run)
    loaded = load_runs(str(tmp_path))
    table = summarize_runs(loaded)
    assert len(loaded) == 24 and len(table) == 8
    paths = make_figures(loaded, table, str(tmp_path / "figures"))
    assert len(paths) == 4  # 2 accuracy-vs-hours charts + 2 summary charts
    assert all(os.path.exists(p) for p in paths)
