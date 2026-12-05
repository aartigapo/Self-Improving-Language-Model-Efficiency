"""Problem-selection strategies: which training problems the model sees, and in what order.

Each training step uses 2 problems (16 answers = 2 problems x 8 attempts), so a 200-step
run trains on 400 problems. A strategy picks those problems from the training split and
puts them in order; the trainer then uses them in exactly that order (no extra shuffling).

The four strategies:
- random:     400 problems picked at random (the baseline)
- curriculum: easy to hard, using the 'level' column (a third of the problems from each
              level, all of level 1 first, then 2, then 3)
- filtering:  try each candidate problem 8 times with the model before training ("probing"),
              and skip problems it solved 0/8 or 8/8, since GRPO learns nothing from them
- target:     probe the same way, and keep only problems solved 30-70% of the time

Probing costs GPU time, and that time IS counted in the run's GPU-hours: whether skipping
useless problems saves more than the probing costs is exactly what we are measuring.

This file has no GPU code. The probing itself (running the model) is passed in as a
function, so everything here can be tested on a laptop with a fake probe.
"""

import pandas as pd

STRATEGIES = ["random", "curriculum", "filtering", "target"]
PROBING_STRATEGIES = {"filtering", "target"}


def problems_needed(max_steps: int, per_device_train_batch_size: int, gradient_accumulation_steps: int,
                    num_generations: int) -> int:
    """How many problems a run trains on: answers per step / attempts per problem, times steps."""
    answers_per_step = per_device_train_batch_size * gradient_accumulation_steps
    return max_steps * answers_per_step // num_generations


# ---------------------------------------------------------------------------
# Strategies that don't need probing
# ---------------------------------------------------------------------------

def select_random(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """n problems in random order."""
    return df.sample(n=min(n, len(df)), random_state=seed).reset_index(drop=True)


def select_curriculum(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """n problems, an equal share from each level, ordered level 1 -> 2 -> 3.

    Within a level the order is random. If n doesn't divide evenly, the extra problems
    go to the hardest levels (e.g. 400 -> 133, 133, 134).
    """
    levels = sorted(df["level"].unique())
    base, extra = divmod(n, len(levels))
    parts = []
    for i, level in enumerate(levels):
        share = base + (1 if i >= len(levels) - extra else 0)
        pool = df[df["level"] == level]
        parts.append(pool.sample(n=min(share, len(pool)), random_state=seed))
    return pd.concat(parts).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Strategies that probe first
# ---------------------------------------------------------------------------

def keep_filtering(solved: int, attempts: int) -> bool:
    """Filtering rule: keep a problem unless the model solved it every time or never.

    TODO (Andrew): return True when 0 < solved < attempts, else False.
    """
    raise NotImplementedError("filtering strategy: see tasks_strategies.md (Andrew)")


def keep_target(solved: int, attempts: int) -> bool:
    """Target-difficulty rule: keep a problem solved 30-70% of the time (both ends included).

    With 8 attempts that means 3, 4 or 5 correct (3/8 = 0.375, 5/8 = 0.625).
    TODO (Esvin): return True when 0.3 <= solved / attempts <= 0.7, else False.
    """
    raise NotImplementedError("target-difficulty strategy: see tasks_strategies.md (Esvin)")


KEEP_RULES = {"filtering": keep_filtering, "target": keep_target}


def select_by_probing(df: pd.DataFrame, n: int, seed: int, probe, keep, batch_size: int,
                      max_candidates: int) -> tuple[pd.DataFrame, dict]:
    """Probe random candidates in batches and keep those that pass the keep rule, until n are kept.

    probe(rows) -> list of how many of the attempts were correct, one number per row.
    keep(solved, attempts) -> True to train on this problem.
    Stops after max_candidates problems even if fewer than n were kept (then the trainer
    simply goes through the kept problems more than once).

    Returns the kept problems (in the order they were probed) and a summary of the probing.
    """
    candidates = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    candidates = candidates.iloc[:max_candidates]
    kept_rows, solved_counts = [], []
    attempts = None
    for start in range(0, len(candidates), batch_size):
        batch = candidates.iloc[start:start + batch_size]
        solved, attempts = probe(batch)
        for (_, row), s in zip(batch.iterrows(), solved):
            solved_counts.append(int(s))
            if keep(int(s), attempts) and len(kept_rows) < n:
                kept_rows.append(row)
        if len(kept_rows) >= n:
            break

    kept = pd.DataFrame(kept_rows, columns=df.columns).reset_index(drop=True)
    info = {
        "probed": len(solved_counts),
        "kept": len(kept),
        "attempts_per_problem": attempts,
        # how many probed problems were solved 0, 1, ..., attempts times
        "solved_histogram": [solved_counts.count(k) for k in range((attempts or 0) + 1)],
    }
    return kept, info


def select_problems(strategy: str, df: pd.DataFrame, n: int, seed: int, probe=None,
                    probe_batch_size: int = 8, max_candidates: int = 1500) -> tuple[pd.DataFrame, dict]:
    """Pick the n training problems for a run, in training order. Returns (problems, info)."""
    if strategy == "random":
        return select_random(df, n, seed), {}
    if strategy == "curriculum":
        return select_curriculum(df, n, seed), {}
    if strategy in PROBING_STRATEGIES:
        if probe is None:
            raise ValueError(f"the {strategy} strategy needs a probe function")
        return select_by_probing(df, n, seed, probe, KEEP_RULES[strategy], probe_batch_size, max_candidates)
    raise ValueError(f"unknown strategy {strategy!r}; choose from {STRATEGIES}")
