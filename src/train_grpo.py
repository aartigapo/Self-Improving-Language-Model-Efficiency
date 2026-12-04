"""Train Qwen with GRPO on one dataset, with one problem-selection strategy and one seed.

Every run uses the frozen settings in configs/base.yaml; only the dataset, strategy and
seed change. Run from the repository root (on a Kaggle T4 GPU):

    python -m src.train_grpo --dataset orca-math --strategy random --seed 1

What gets measured (all logged to W&B, and saved to results/runs/<run_name>.json):
- eval/accuracy: accuracy on a fixed 200-problem sample of the test set, checked at
  step 0 (before training) and every 50 steps
- eval/gpu_hours: training time so far, NOT counting the time spent on these checks,
  so every strategy is measured the same way
- final/test_accuracy: accuracy on the full test set at the end of training
"""

import argparse
import importlib
import json
import os
import time

import yaml

# Per-dataset settings. The checker module must provide check(model_text, reference).
DATASETS = {
    "orca-math": {
        "checker": "src.number_checker",
        "instruction": "Show your steps, then end with 'Answer: <number>'.",
    },
    "calculus": {
        "checker": "src.sympy_checker",
        "instruction": "Show your steps, then end with 'Answer: <expression>'.",
    },
}

STRATEGIES = ["random"]  # filtering, target-difficulty and easy-to-hard are added next


def load_config(path: str) -> dict:
    """Read the frozen settings from a YAML file."""
    with open(path) as f:
        return yaml.safe_load(f)


def run_name(dataset: str, strategy: str, seed: int) -> str:
    """Standard run name, e.g. 'orca-math-random-seed1'."""
    return f"{dataset}-{strategy}-seed{seed}"


def build_prompt(question: str, dataset: str) -> list[dict]:
    """The chat message the model sees: the question plus our answer-format instruction."""
    instruction = DATASETS[dataset]["instruction"]
    return [{"role": "user", "content": f"{question}\n\n{instruction}"}]


def load_checker(dataset: str):
    """The team's answer checker for this dataset: check(model_text, reference) -> 0 or 1."""
    return importlib.import_module(DATASETS[dataset]["checker"]).check


def make_reward(check):
    """Wrap a checker as a GRPO reward function: 1.0 for a correct answer, else 0.0.

    GRPO passes each answer as a chat message, and every other dataset column as a
    keyword argument (here: answer, the reference).
    """

    def correctness(completions, answer, **kwargs):
        return [float(check(completion[0]["content"], ref)) for completion, ref in zip(completions, answer)]

    return correctness


def summarize(correct: list[int], levels: list[int]) -> dict:
    """Overall accuracy plus accuracy per difficulty level."""
    summary = {"accuracy": sum(correct) / len(correct) if correct else 0.0, "n": len(correct)}
    for level in sorted(set(levels)):
        scores = [c for c, lvl in zip(correct, levels) if lvl == level]
        summary[f"accuracy_level_{level}"] = sum(scores) / len(scores)
    return summary


def evaluate(model, tokenizer, rows, dataset: str, check, batch_size: int, max_new_tokens: int) -> list[int]:
    """Greedy answer to every problem in rows (one per problem); returns 1/0 per problem."""
    import torch

    old_side = tokenizer.padding_side
    tokenizer.padding_side = "left"  # batched generation needs left padding
    was_training = model.training
    model.eval()
    correct = []
    try:
        for start in range(0, len(rows), batch_size):
            batch = rows[start : start + batch_size]
            texts = [
                tokenizer.apply_chat_template(build_prompt(q, dataset), tokenize=False, add_generation_prompt=True)
                for q in batch["question"]
            ]
            inputs = tokenizer(texts, return_tensors="pt", padding=True).to(model.device)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                output = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
            answers = tokenizer.batch_decode(output[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True)
            correct += [check(a, ref) for a, ref in zip(answers, batch["answer"])]
    finally:
        tokenizer.padding_side = old_side
        if was_training:
            model.train()
    return correct


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    parser.add_argument("--strategy", required=True, choices=STRATEGIES)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--max-steps", type=int, default=None, help="override, for quick tests only")
    args = parser.parse_args()

    import torch
    import wandb
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    cfg = load_config(args.config)
    max_steps = args.max_steps or cfg["max_steps"]
    name = run_name(args.dataset, args.strategy, args.seed)
    if args.max_steps:
        name += f"-test{args.max_steps}"
    os.environ.setdefault("WANDB_ENTITY", cfg["wandb_entity"])
    os.environ.setdefault("WANDB_PROJECT", cfg["wandb_project"])

    # Data: the team's splits on Hugging Face. The evaluation sample uses a fixed seed (0),
    # NOT the run's seed, so every run is checked on exactly the same 200 problems.
    repo = f"{cfg['hf_org']}/{args.dataset}"
    train = load_dataset(repo, split="train")
    test = load_dataset(repo, split="test")
    eval_rows = test.shuffle(seed=0).select(range(min(cfg["eval_subset_size"], len(test))))
    eval_ids = set(eval_rows["id"])
    train = train.map(lambda row: {"prompt": build_prompt(row["question"], args.dataset)})

    check = load_checker(args.dataset)

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_id"])
    model = AutoModelForCausalLM.from_pretrained(cfg["model_id"], dtype=torch.float32)

    class AccuracyTracker(TrainerCallback):
        """Checks accuracy at step 0 and every eval_every steps, and tracks training time
        without the time spent checking (so GPU-hours compare fairly between strategies)."""

        def __init__(self):
            self.trainer = None
            self.start = None
            self.eval_seconds = 0.0
            self.history = []

        def gpu_hours(self):
            return (time.time() - self.start - self.eval_seconds) / 3600

        def check_accuracy(self, rows):
            began = time.time()
            correct = evaluate(
                self.trainer.model, tokenizer, rows, args.dataset, check,
                cfg["eval_batch_size"], cfg["max_completion_length"],
            )
            self.eval_seconds += time.time() - began
            return correct

        def record(self, step, summary):
            point = {"step": step, "gpu_hours": round(self.gpu_hours(), 4), **summary}
            self.history.append(point)
            print(f"[eval] step {step}: accuracy {summary['accuracy']:.3f} at {point['gpu_hours']:.3f} GPU-hours")
            if wandb.run is not None:
                wandb.log({**{f"eval/{k}": v for k, v in point.items() if k != "step"}, "train/global_step": step})

        def on_train_begin(self, train_args, state, control, **kwargs):
            self.start = time.time()
            correct = self.check_accuracy(eval_rows)
            self.record(0, summarize(correct, eval_rows["level"]))

        def on_step_end(self, train_args, state, control, **kwargs):
            step = state.global_step
            if step % cfg["eval_every"] == 0 and step < max_steps:
                correct = self.check_accuracy(eval_rows)
                self.record(step, summarize(correct, eval_rows["level"]))

        def on_train_end(self, train_args, state, control, **kwargs):
            # One pass over the full test set gives both the final test accuracy and the
            # last point on the 200-problem curve (those problems are part of the test set).
            correct = self.check_accuracy(test)
            final = summarize(correct, test["level"])
            in_sample = [c for c, i in zip(correct, test["id"]) if i in eval_ids]
            in_sample_levels = [lvl for lvl, i in zip(test["level"], test["id"]) if i in eval_ids]
            self.record(state.global_step, summarize(in_sample, in_sample_levels))
            print(f"[final] full test accuracy {final['accuracy']:.3f} on {final['n']} problems")
            if wandb.run is not None:
                wandb.log({**{f"final/test_{k}": v for k, v in final.items()}, "train/global_step": state.global_step})
                wandb.run.summary["final/gpu_hours"] = round(self.gpu_hours(), 4)

            os.makedirs("results/runs", exist_ok=True)
            with open(f"results/runs/{name}.json", "w") as f:
                json.dump({"run_name": name, "dataset": args.dataset, "strategy": args.strategy,
                           "seed": args.seed, "max_steps": max_steps, "curve": self.history,
                           "final_test": final, "gpu_hours": round(self.gpu_hours(), 4)}, f, indent=2)

    tracker = AccuracyTracker()

    training_args = GRPOConfig(
        output_dir=f"outputs/{name}",
        run_name=name,
        seed=args.seed,
        max_steps=max_steps,
        learning_rate=cfg["learning_rate"],
        per_device_train_batch_size=cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        num_generations=cfg["num_generations"],
        max_completion_length=cfg["max_completion_length"],
        logging_steps=1,
        report_to="wandb",
        fp16=True,
        bf16=False,  # T4 GPUs don't support bf16
        save_strategy="no",
    )
    lora = LoraConfig(
        r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], lora_dropout=cfg["lora_dropout"],
        target_modules="all-linear", task_type="CAUSAL_LM",
    )

    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=make_reward(check),
        args=training_args,
        train_dataset=train,
        peft_config=lora,
        callbacks=[tracker],
    )
    tracker.trainer = trainer
    trainer.train()
    trainer.save_model(f"outputs/{name}/final")  # the trained LoRA weights
    wandb.finish()


if __name__ == "__main__":
    main()
