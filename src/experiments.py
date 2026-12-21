"""Ablations, bigger runs with confidence intervals, and the error analysis.

Usage (from the repository root, on a GPU, after downloading the data):

    python -m src.experiments --part train       # every classifier (~5 min)
    python -m src.experiments --part main        # 200 texts per fast method (~15 min)
    python -m src.experiments --part ablations   # FUDGE ablations, 100 texts each (~20 min)
    python -m src.experiments --part pplm        # 200 texts per PPLM method (~65 min)
    python -m src.experiments --part analyze     # tables, tests, error analysis

Each part saves its texts under ``results/``, so the parts can be run in
separate sessions. ``analyze`` uses whatever has been generated so far.

The ablations change ONE FUDGE setting at a time, the others staying at the
main values (λ = 3, top_k = 50, judge trained on 64 tokens):

* ``strength``: λ, how much the judge counts against GPT-2.
* ``top_k``: how many of GPT-2's candidates the judge re-scores.
* ``judge_length``: how much of each review the judge was trained on.
* ``food_strength``: λ of the food judge next to the positive judge
  (0 = one control, > 0 = two controls), plus food judge alone.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch

from models.advanced import fudge_generate, load_judge
from models.baseline import GPT2Generator
from models.utils import get_device, load_config
from src.error_analysis import error_counts, examples, find_errors
from src.inference import build_methods, generate_all, load_steering_models, score
from src.preprocessing import mentions_food
from src.significance import ci_table, compare_to

RESULTS = Path("results")


def judge_path(config: dict, length: int) -> str:
    """Where the sentiment judge trained on ``length`` tokens is saved."""
    if length == config["fudge"]["max_length"]:
        return config["fudge"]["judge_path"]
    return f"checkpoints/fudge_judge_len{length}.pt"


def part_train(config: dict, generator: GPT2Generator) -> None:
    """Train every classifier that is not saved yet."""
    from src.training import train_judge, train_pplm_discriminator

    Path("checkpoints").mkdir(exist_ok=True)
    jobs = [(judge_path(config, n), lambda n=n: train_judge(config, "sentiment", max_length=n))
            for n in config["experiments"]["ablations"]["judge_length"]]
    jobs += [(config["fudge"]["topic_judge_path"], lambda: train_judge(config, "topic")),
             (config["pplm"]["discriminator_path"],
              lambda: train_pplm_discriminator(config, generator))]
    for path, train in jobs:
        if Path(path).exists():
            print(f"{path} already trained")
            continue
        print(f"== training {path} ==", flush=True)
        model, history = train()
        torch.save(model.state_dict(), path)
        pd.DataFrame(history).to_csv(RESULTS / f"history_{Path(path).stem}.csv", index=False)


def part_generate(config: dict, generator: GPT2Generator, names: list[str], out: str) -> None:
    """Generate and score 200 texts for each method in ``names``."""
    exp = config["experiments"]
    methods = build_methods(config, generator, load_steering_models(config, generator))
    df = generate_all({n: methods[n] for n in names}, exp["prompts"], exp["main_seeds"])
    score(df, config).to_csv(RESULTS / out, index=False)


def part_ablations(config: dict, generator: GPT2Generator) -> None:
    """Generate and score 100 texts per ablation setting (FUDGE only)."""
    exp, gen, f = config["experiments"], config["generation"], config["fudge"]
    abl = exp["ablations"]
    models = load_steering_models(config, generator)
    pos, food = models["pos_judge"], models["food_judge"]
    sizes = {"emb_dim": f["emb_dim"], "hidden_dim": f["hidden_dim"]}
    lam, k = f["combo_strength"], gen["top_k"]
    n = gen["max_new_tokens"]

    def fudge(judge: torch.nn.Module, strength: float = lam, top_k: int = k,
              extra: tuple | list = ()) -> Callable[[str, int], str]:
        """A ``(prompt, seed) -> text`` function for one FUDGE setting."""
        return lambda pr, sd: fudge_generate(generator, judge, pr, sd, max_new_tokens=n,
                                             top_k=top_k, strength=strength,
                                             extra_judges=extra)

    settings = []   # (ablation, setting, function)
    settings += [("strength", f"λ={s:g}", fudge(pos, strength=s)) for s in abl["strength"]]
    settings += [("top_k", f"k={t}", fudge(pos, top_k=t)) for t in abl["top_k"]]
    for length in abl["judge_length"]:
        judge = load_judge(judge_path(config, length), len(generator.tokenizer),
                           generator.device, **sizes)
        settings.append(("judge_length", f"{length} tokens", fudge(judge)))
    settings += [("food_strength", f"pos λ=3, food λ={s:g}", fudge(pos, extra=[(food, s)]))
                 for s in abl["food_strength"]]
    settings.append(("food_strength", "food λ=3 only", fudge(food, strength=lam)))

    frames = []
    for ablation, setting, method in settings:
        df = generate_all({f"{ablation} | {setting}": method},
                          exp["prompts"], exp["ablation_seeds"])
        df["ablation"], df["setting"] = ablation, setting
        frames.append(df)
    score(pd.concat(frames, ignore_index=True), config).to_csv(
        RESULTS / "ablations.csv", index=False)


def add_outcomes(df: pd.DataFrame) -> pd.DataFrame:
    """Per-text 0/1 columns: positive, mentions food, both."""
    df = df.copy()
    df["text"] = df["text"].fillna("")
    df["is_positive"] = (df["label"] == "POSITIVE").astype(float)
    df["is_food"] = df["text"].map(mentions_food).astype(float)
    df["is_both"] = df["is_positive"] * df["is_food"]
    return df


METRICS = {
    "positive": ("is_positive", np.mean),
    "food": ("is_food", np.mean),
    "both": ("is_both", np.mean),
    "perplexity": ("perplexity", np.median),
}


def part_analyze(config: dict) -> None:
    """Print and save every table: CIs, tests, ablations, error analysis."""
    exp = config["experiments"]
    pd.set_option("display.width", 200, "display.max_colwidth", 140)
    out = []

    main = [pd.read_csv(RESULTS / f) for f in ("main.csv", "main_pplm.csv")
            if (RESULTS / f).exists()]
    if main:
        df = add_outcomes(pd.concat(main, ignore_index=True))
        cis = ci_table(df, METRICS, exp["n_boot"])
        out.append(("Main methods, 95% bootstrap confidence intervals", cis))
        sentiment = df[~df["method"].isin(exp["food_methods"])]
        out.append(("Positive rate vs prompt prefix (paired permutation test)",
                    compare_to(sentiment, "is_positive", "prompt_prefix")))
        out.append(("Positive rate vs FUDGE alone",
                    compare_to(sentiment[sentiment.method != "prompt_prefix"],
                               "is_positive", "fudge")))
        food = df[df["method"].isin(exp["food_methods"])]
        if food["method"].nunique() > 1:
            out.append(("Positive AND food vs 'Positive review about the food:' prefix",
                        compare_to(food, "is_both", "prefix_pos+food")))

        errors = find_errors(df, tuple(exp["food_methods"]),
                             incoherent_ppl=exp["incoherent_ppl"])
        errors.to_csv(RESULTS / "errors.csv", index=False)
        out.append((f"Error types ({len(errors)} failed texts)", error_counts(errors)))
        out.append(("Error examples", examples(errors, per_type=4)))

    if (RESULTS / "ablations.csv").exists():
        ab = add_outcomes(pd.read_csv(RESULTS / "ablations.csv"))
        for name, group in ab.groupby("ablation", sort=False):
            table = ci_table(group, METRICS, exp["n_boot"])
            table["method"] = table["method"].str.split(" | ", regex=False).str[1]
            out.append((f"Ablation: {name}", table.rename(columns={"method": "setting"})))

    with open(RESULTS / "analysis.md", "w", encoding="utf-8") as fh:
        for title, table in out:
            print(f"\n=== {title} ===\n{table.to_string()}")
            fh.write(f"## {title}\n\n{table.to_markdown()}\n\n")
    print(f"\nSaved {RESULTS / 'analysis.md'}")


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--part", required=True,
                        choices=["train", "main", "ablations", "pplm", "analyze"])
    args = parser.parse_args()
    config = load_config(args.config)
    RESULTS.mkdir(exist_ok=True)

    if args.part == "analyze":
        part_analyze(config)
        return
    generator = GPT2Generator(config["model"]["name"], get_device())
    if args.part == "train":
        part_train(config, generator)
    elif args.part == "main":
        part_generate(config, generator, config["experiments"]["main_methods"], "main.csv")
    elif args.part == "pplm":
        part_generate(config, generator, config["experiments"]["pplm_methods"], "main_pplm.csv")
    else:
        part_ablations(config, generator)


if __name__ == "__main__":
    main()
