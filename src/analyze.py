"""Turn the runs' results files into the report's tables and charts.

Run from the repository root, after copying every run's JSON file into results/runs/:

    python -m src.analyze                      # uses results/runs, writes to results/
    python -m src.analyze --target-fraction 0.8

Main metric: GPU-hours to reach a target accuracy (lower is better). The target is the
same for every strategy within a dataset: the random baseline's starting accuracy plus
90% of the improvement random training achieves (see target_accuracy).

Outputs:
- results/summary.csv: one row per dataset x strategy (means and 95% bootstrap CIs over seeds)
- results/figures/accuracy_vs_gpu_hours_<dataset>.png
- results/figures/gpu_hours_to_target.png
- results/figures/final_accuracy_by_level.png
"""

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

STRATEGY_ORDER = ["random", "curriculum", "filtering", "target"]
COLORS = {"random": "#7f7f7f", "curriculum": "#1f77b4", "filtering": "#ff7f0e", "target": "#2ca02c"}
ANSWERS_PER_PROBLEM = 8  # GRPO attempts per training problem


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_runs(folder: str) -> list[dict]:
    """Every finished run in the folder. Skips test runs ('-test' in the name) and runs
    that stopped before the end (status 'in_progress'), and says which were skipped."""
    runs = []
    for path in sorted(glob.glob(os.path.join(folder, "*.json"))):
        with open(path) as f:
            run = json.load(f)
        name = run.get("run_name", os.path.basename(path))
        if "-test" in name:
            continue
        if run.get("status", "complete") != "complete" or run.get("final_test") is None:
            print(f"[skip] {name}: did not finish (no final test accuracy)")
            continue
        runs.append(run)
    return runs


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def target_accuracy(runs: list[dict], dataset: str, fraction: float = 0.9) -> float | None:
    """start + fraction * (end - start), where start/end are the random runs' mean accuracy
    at the first and last point of the curve. The same target applies to every strategy."""
    baseline = [r for r in runs if r["dataset"] == dataset and r["strategy"] == "random"]
    if not baseline:
        return None
    start = float(np.mean([r["curve"][0]["accuracy"] for r in baseline]))
    end = float(np.mean([r["curve"][-1]["accuracy"] for r in baseline]))
    if end <= start:
        print(f"[warning] {dataset}: random training did not improve accuracy "
              f"({start:.3f} -> {end:.3f}); using the end accuracy as the target")
        return end
    return start + fraction * (end - start)


def _crossing(curve: list[dict], target: float, x_key: str) -> float | None:
    """First x (GPU-hours or step) where accuracy reaches target, interpolating linearly
    between accuracy checks. None if never reached."""
    for i, point in enumerate(curve):
        if point["accuracy"] >= target:
            if i == 0:
                return float(point[x_key])
            prev = curve[i - 1]
            gain = point["accuracy"] - prev["accuracy"]
            share = (target - prev["accuracy"]) / gain if gain > 0 else 1.0
            return float(prev[x_key] + share * (point[x_key] - prev[x_key]))
    return None


def gpu_hours_to_target(curve: list[dict], target: float) -> float | None:
    return _crossing(curve, target, "gpu_hours")


def steps_to_target(curve: list[dict], target: float) -> float | None:
    return _crossing(curve, target, "step")


def answers_generated(run: dict) -> int:
    """Model answers generated: training (problems x 8) plus probing (probed x attempts)."""
    selection = run.get("selection", {}) or {}
    trained = selection.get("n_selected", 0) * ANSWERS_PER_PROBLEM
    probed = (selection.get("probed", 0) or 0) * (selection.get("attempts_per_problem", 0) or 0)
    return int(trained + probed)


def bootstrap_ci(values, n_boot: int = 10000, seed: int = 0):
    """(mean, low, high): mean of the values and its 95% bootstrap confidence interval."""
    values = [v for v in values if v is not None]
    if not values:
        return (None, None, None)
    if len(values) == 1:
        return (values[0], values[0], values[0])
    data = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = rng.choice(data, size=(n_boot, len(data)), replace=True).mean(axis=1)
    return (float(data.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


# ---------------------------------------------------------------------------
# Summary table
# ---------------------------------------------------------------------------

def summarize_runs(runs: list[dict], fraction: float = 0.9) -> pd.DataFrame:
    """One row per dataset x strategy, with means and 95% CIs over seeds."""
    rows = []
    for dataset in sorted({r["dataset"] for r in runs}):
        target = target_accuracy(runs, dataset, fraction)
        for strategy in STRATEGY_ORDER:
            group = [r for r in runs if r["dataset"] == dataset and r["strategy"] == strategy]
            if not group:
                continue
            hours = [gpu_hours_to_target(r["curve"], target) if target is not None else None for r in group]
            reached = [h for h in hours if h is not None]
            h_mean, h_low, h_high = bootstrap_ci(reached)
            a_mean, a_low, a_high = bootstrap_ci([r["final_test"]["accuracy"] for r in group])
            row = {
                "dataset": dataset,
                "strategy": strategy,
                "seeds": len(group),
                "reached": f"{len(reached)}/{len(group)}",
                "target_accuracy": target,
                "gpu_hours_to_target_mean": h_mean,
                "gpu_hours_to_target_low": h_low,
                "gpu_hours_to_target_high": h_high,
                "steps_to_target_mean": bootstrap_ci(
                    [steps_to_target(r["curve"], target) for r in group] if target is not None else [])[0],
                "final_accuracy_mean": a_mean,
                "final_accuracy_low": a_low,
                "final_accuracy_high": a_high,
                "total_gpu_hours_mean": float(np.mean([r["gpu_hours"] for r in group])),
                "probe_gpu_hours_mean": float(np.mean(
                    [(r.get("selection", {}) or {}).get("probe_gpu_hours", 0) or 0 for r in group])),
                "answers_generated_mean": float(np.mean([answers_generated(r) for r in group])),
            }
            for level in (1, 2, 3):
                key = f"accuracy_level_{level}"
                scores = [r["final_test"][key] for r in group if key in r["final_test"]]
                row[f"final_accuracy_level_{level}_mean"] = float(np.mean(scores)) if scores else None
            rows.append(row)

    table = pd.DataFrame(rows)
    if table.empty:
        return table
    savings = []
    for _, row in table.iterrows():
        base = table[(table["dataset"] == row["dataset"]) & (table["strategy"] == "random")]
        base_hours = base["gpu_hours_to_target_mean"].iloc[0] if len(base) else None
        mine = row["gpu_hours_to_target_mean"]
        if base_hours and mine is not None and not pd.isna(base_hours) and not pd.isna(mine):
            savings.append(100 * (1 - mine / base_hours))
        else:
            savings.append(None)
    table.insert(table.columns.get_loc("gpu_hours_to_target_high") + 1, "savings_vs_random_pct", savings)
    return table


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------

def mean_curve(group: list[dict]) -> tuple[list[float], list[float]]:
    """Average GPU-hours and accuracy at each accuracy check, over the runs in group."""
    length = min(len(r["curve"]) for r in group)
    hours = [float(np.mean([r["curve"][i]["gpu_hours"] for r in group])) for i in range(length)]
    acc = [float(np.mean([r["curve"][i]["accuracy"] for r in group])) for i in range(length)]
    return hours, acc


def make_figures(runs: list[dict], table: pd.DataFrame, out_dir: str) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)
    paths = []
    datasets = sorted({r["dataset"] for r in runs})

    # 1. Accuracy vs GPU-hours, one chart per dataset (the key chart)
    for dataset in datasets:
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        for strategy in STRATEGY_ORDER:
            group = [r for r in runs if r["dataset"] == dataset and r["strategy"] == strategy]
            if not group:
                continue
            hours, acc = mean_curve(group)
            ax.plot(hours, acc, marker="o", color=COLORS[strategy], label=f"{strategy} (n={len(group)})")
        target = table[table["dataset"] == dataset]["target_accuracy"].dropna()
        if len(target):
            ax.axhline(target.iloc[0], linestyle="--", color="black", linewidth=1, label="target accuracy")
        ax.set_xlabel("GPU-hours (including probing)")
        ax.set_ylabel("Accuracy (200 test problems)")
        ax.set_title(f"{dataset}: accuracy vs GPU-hours")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        path = os.path.join(out_dir, f"accuracy_vs_gpu_hours_{dataset}.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        paths.append(path)

    # 2. GPU-hours to target, bars with 95% CI
    fig, axes = plt.subplots(1, len(datasets), figsize=(5 * len(datasets), 4), squeeze=False)
    for ax, dataset in zip(axes[0], datasets):
        sub = table[table["dataset"] == dataset]
        x = np.arange(len(sub))
        means = sub["gpu_hours_to_target_mean"].astype(float).fillna(0).to_numpy()
        lows = sub["gpu_hours_to_target_low"].astype(float).fillna(0).to_numpy()
        highs = sub["gpu_hours_to_target_high"].astype(float).fillna(0).to_numpy()
        ax.bar(x, means, yerr=[means - lows, highs - means], capsize=4,
               color=[COLORS[s] for s in sub["strategy"]])
        for xi, (m, reached) in enumerate(zip(means, sub["reached"])):
            seeds_reached, seeds = reached.split("/")
            if seeds_reached != seeds:
                ax.text(xi, m, reached, ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x, sub["strategy"])
        ax.set_ylabel("GPU-hours to target (lower is better)")
        ax.set_title(dataset)
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    path = os.path.join(out_dir, "gpu_hours_to_target.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    paths.append(path)

    # 3. Final accuracy per level
    fig, axes = plt.subplots(1, len(datasets), figsize=(5 * len(datasets), 4), squeeze=False)
    for ax, dataset in zip(axes[0], datasets):
        sub = table[table["dataset"] == dataset]
        width = 0.8 / max(len(sub), 1)
        for i, (_, row) in enumerate(sub.iterrows()):
            values = [row.get(f"final_accuracy_level_{lvl}_mean") or 0 for lvl in (1, 2, 3)]
            ax.bar(np.arange(3) + i * width, values, width, color=COLORS[row["strategy"]], label=row["strategy"])
        ax.set_xticks(np.arange(3) + width * (len(sub) - 1) / 2, ["level 1", "level 2", "level 3"])
        ax.set_ylabel("Final test accuracy")
        ax.set_title(dataset)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    path = os.path.join(out_dir, "final_accuracy_by_level.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    paths.append(path)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", default="results/runs")
    parser.add_argument("--out", default="results")
    parser.add_argument("--target-fraction", type=float, default=0.9)
    args = parser.parse_args()

    runs = load_runs(args.runs)
    if not runs:
        raise SystemExit(f"No finished runs found in {args.runs}")
    print(f"Loaded {len(runs)} finished runs")
    table = summarize_runs(runs, args.target_fraction)
    os.makedirs(args.out, exist_ok=True)
    table.to_csv(os.path.join(args.out, "summary.csv"), index=False)
    with pd.option_context("display.max_columns", None, "display.width", 200):
        print(table.round(3).to_string(index=False))
    for path in make_figures(runs, table, os.path.join(args.out, "figures")):
        print(f"[figure] {path}")


if __name__ == "__main__":
    main()
