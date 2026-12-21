"""Length as a third constraint: evaluation of ``models/length.py``.

Usage (from the repository root, on a GPU, after ``--part train`` of
``src/experiments.py``):

    python -m src.length_experiment            # generate, score, print tables

For each target length (15, 30 and 60 tokens) and each of 20 prompts × 5
seeds = 100 texts, three methods are compared, all with GPT-2 top-k sampling:

* ``cut``: generate exactly ``target`` tokens (the fixed-length baseline:
  right length, but usually cut mid-sentence).
* ``length``: the length rule (no early end before the target, growing
  bonus for sentence ends after it, stop at the first sentence end).
* ``length+fudge+prefix``: the length rule combined with the best sentiment
  control (FUDGE λ = 3 + "Positive review: "), to check that the three
  constraints work together.

Outputs ``results/length.csv`` (every text) and ``results/length_summary.md``.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch

from models.advanced import fudge_generate, load_judge
from models.baseline import GPT2Generator
from models.length import ends_sentence
from models.utils import get_device, load_config
from src.inference import score
from src.significance import bootstrap_ci

RESULTS = Path("results")


def build_length_methods(config: dict, generator: GPT2Generator,
                         judge: torch.nn.Module) -> dict:
    """Methods as functions ``(prompt, seed, target) -> continuation``."""
    gen, lc = config["generation"], config["length"]
    common = {"top_k": gen["top_k"], "temperature": gen["temperature"]}
    rule = {"length_slack": lc["slack"], "end_bonus": lc["end_bonus"]}
    return {
        "cut": lambda pr, sd, n: fudge_generate(
            generator, judge, pr, sd, strength=0, max_new_tokens=n, **common),
        "length": lambda pr, sd, n: fudge_generate(
            generator, judge, pr, sd, strength=0, target_length=n, **rule, **common),
        "length+fudge+prefix": lambda pr, sd, n: fudge_generate(
            generator, judge, pr, sd, strength=config["fudge"]["combo_strength"],
            gpt2_prefix=config["prompt_prefix"], target_length=n, **rule, **common),
    }


def generate_length_texts(config: dict, generator: GPT2Generator, methods: dict) -> pd.DataFrame:
    """Generate every (method, target, prompt, seed) text and count its tokens."""
    rows = []
    prompts, seeds = config["experiments"]["prompts"], config["length"]["seeds"]
    for target in config["length"]["targets"]:
        for name, fn in methods.items():
            print(f"Generating: {name}, target {target}", flush=True)
            for prompt in prompts:
                for seed in seeds:
                    text = fn(prompt, seed, target)
                    rows.append({"method": name, "target": target, "prompt": prompt,
                                 "seed": seed, "text": text,
                                 "n_tokens": len(generator.tokenizer(text)["input_ids"])})
    return pd.DataFrame(rows)


def summarize_length(df: pd.DataFrame, target_label: str = "POSITIVE") -> pd.DataFrame:
    """One row per (target, method): length error, complete sentences,
    positive rate with its 95% bootstrap interval, and median perplexity."""
    rows = []
    for (target, method), g in df.groupby(["target", "method"], sort=False):
        err = (g["n_tokens"] - target).abs()
        positive = (g["label"] == target_label).astype(float).to_numpy()
        _, lo, hi = bootstrap_ci(positive)
        rows.append({
            "target": target, "method": method, "n": len(g),
            "mean_tokens": round(g["n_tokens"].mean(), 1),
            "mean_abs_error": round(err.mean(), 1),
            "within_5": round((err <= 5).mean(), 2),
            "complete_sentence": round(g["text"].map(ends_sentence).mean(), 2),
            "positive": round(positive.mean(), 2),
            "positive_ci": f"{lo:.2f}–{hi:.2f}",
            "perplexity": round(g["perplexity"].median(), 1),
        })
    return pd.DataFrame(rows)


def main() -> None:
    """Run every length method on every target length and save the scores."""
    config = load_config("configs/config.yaml")
    RESULTS.mkdir(exist_ok=True)
    generator = GPT2Generator(config["model"]["name"], get_device())
    f = config["fudge"]
    judge = load_judge(f["judge_path"], len(generator.tokenizer), generator.device,
                       emb_dim=f["emb_dim"], hidden_dim=f["hidden_dim"])
    df = generate_length_texts(config, generator, build_length_methods(config, generator, judge))
    df = score(df, config)
    df.to_csv(RESULTS / "length.csv", index=False)
    table = summarize_length(df)
    print(table.to_string(index=False))
    (RESULTS / "length_summary.md").write_text(table.to_markdown(index=False))


if __name__ == "__main__":
    main()
