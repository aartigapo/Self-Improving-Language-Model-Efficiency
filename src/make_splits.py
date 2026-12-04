"""Make the train / validation / test splits for both datasets, balanced by level.

Run from the repo root (run the two prep scripts first):
    python -m src.make_splits             # make the splits and print the table
    python -m src.make_splits --upload    # ...then upload them to Hugging Face

The splits are made once, with seed 42, and uploaded as private datasets.
Everyone loads those exact files, e.g.:
    load_dataset(f"{HF_ORG}/orca-math", split="test")

Uploading needs a Hugging Face Write token: run `huggingface-cli login` once, or
set the HF_TOKEN environment variable. Never put the token in the code.
"""

import argparse
from pathlib import Path

import pandas as pd
from datasets import Dataset, DatasetDict
from sklearn.model_selection import train_test_split

HF_ORG = "Self-Improving-LM"  # the org's handle; its display name is "Self-Improving-Language-Model-Efficiency"
SEED = 42

# Orca-Math has far more problems than we need, so training is a 50,000-row sample.
# Calculus is small: test and validation are fractions of all rows, training is the rest.
DATASETS = {
    "orca-math": {
        "path": Path("data/orca_math_clean.parquet"),
        "sizes": lambda n: {"n_test": 1000, "n_val": 500, "n_train": 50000},
    },
    "calculus": {
        "path": Path("data/calculus_clean.parquet"),
        "sizes": lambda n: {"n_test": round(0.175 * n), "n_val": round(0.075 * n), "n_train": None},
    },
}


def make_splits(df: pd.DataFrame, n_test: int, n_val: int, n_train: int | None = None, seed: int = 42):
    """Split df into (train, val, test), balanced by the 'level' column.

    Takes the test set out first, then validation, then training from what's left.
    n_train=None means: use everything that's left for training.
    """
    rest, test = train_test_split(df, test_size=n_test, stratify=df["level"], random_state=seed)
    rest, val = train_test_split(rest, test_size=n_val, stratify=rest["level"], random_state=seed)
    if n_train is None or n_train == len(rest):
        train = rest
    else:
        train, _ = train_test_split(rest, train_size=n_train, stratify=rest["level"], random_state=seed)
    return tuple(split.reset_index(drop=True) for split in (train, val, test))


def split_table(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Rows per split and per level, with totals."""
    counts = {name: split["level"].value_counts().sort_index() for name, split in
              [("train", train), ("validation", val), ("test", test)]}
    table = pd.DataFrame(counts).T
    table.columns = [f"level {level}" for level in table.columns]
    table["total"] = table.sum(axis=1)
    return table


def upload(name: str, train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame) -> None:
    """Push the three splits to the team's Hugging Face organization as one private dataset."""
    DatasetDict({
        "train": Dataset.from_pandas(train, preserve_index=False),
        "validation": Dataset.from_pandas(val, preserve_index=False),
        "test": Dataset.from_pandas(test, preserve_index=False),
    }).push_to_hub(f"{HF_ORG}/{name}", private=True)
    print(f"Uploaded {HF_ORG}/{name} (private)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--upload", action="store_true", help="upload the splits to Hugging Face")
    parser.add_argument("--only", choices=list(DATASETS), help="make splits for one dataset only")
    args = parser.parse_args()

    if args.upload and HF_ORG.startswith("<"):
        raise SystemExit("Set HF_ORG in src/make_splits.py to the team's Hugging Face organization first.")

    for name, config in DATASETS.items():
        if args.only and name != args.only:
            continue
        if not config["path"].exists():
            print(f"\n{name}: {config['path']} not found. Run its prep script first; skipping.")
            continue

        df = pd.read_parquet(config["path"])
        sizes = config["sizes"](len(df))
        train, val, test = make_splits(df, seed=SEED, **sizes)

        print(f"\n{name}: {len(df):,} clean rows, seed {SEED}")
        print(split_table(train, val, test).to_string())

        if args.upload:
            upload(name, train, val, test)


if __name__ == "__main__":
    main()
