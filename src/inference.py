"""Run the baselines and FUDGE, then score them.

Usage (from the repository root):

    python -m src.inference --config configs/config.yaml             # baselines only
    python -m src.inference --config configs/config.yaml --fudge     # + FUDGE
    python -m src.inference --config configs/config.yaml --all       # + PPLM, combos

``--fudge`` needs a trained judge (``python -m src.training``); ``--all``
also needs the topic judge and the PPLM discriminator (see ``src/training.py``).

For every prompt and every seed in the config, the script generates one
text with each method, scores it with the sentiment judge (and, with
``--fudge``, with a perplexity model), saves all texts to
``results/baselines.csv`` or ``results/fudge.csv`` and prints a summary table.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from models.advanced import fudge_generate, load_judge
from models.baseline import GPT2Generator, generate_plain, generate_with_prefix
from models.pplm import bow_token_ids, load_discriminator, pplm_generate
from models.utils import get_device, load_config
from src.evaluation import (PerplexityScorer, SentimentJudge, control_accuracy,
                            distinct_n, topic_rate)
from src.preprocessing import FOOD_WORDS


def run_baselines(config: dict) -> pd.DataFrame:
    """Generate and score texts for both baselines.

    Args:
        config: Settings loaded from ``configs/config.yaml``.

    Returns:
        A table with one row per generated text: method, prompt, seed, text,
        judge label and judge confidence.
    """
    device = get_device()
    print(f"Using device: {device}")
    generator = GPT2Generator(config["model"]["name"], device)
    gen_kwargs = config["generation"]

    # 1) Generate all texts.
    rows = []
    for prompt in config["prompts"]:
        for seed in config["seeds"]:
            rows.append({"method": "plain_gpt2", "prompt": prompt, "seed": seed,
                         "text": generate_plain(generator, prompt, seed, gen_kwargs)})
            rows.append({"method": "prompt_prefix", "prompt": prompt, "seed": seed,
                         "text": generate_with_prefix(generator, prompt,
                                                      config["prompt_prefix"],
                                                      seed, gen_kwargs)})
    df = pd.DataFrame(rows)

    # 2) Score them. The judge sees prompt + continuation, i.e. the full
    #    sentence a reader would see (without the "Positive review:" prefix).
    judge = SentimentJudge(config["evaluation"]["sentiment_model"], device)
    predictions = judge.score((df["prompt"] + df["text"]).tolist())
    df["label"] = [p["label"] for p in predictions]
    df["confidence"] = [p["score"] for p in predictions]
    return df


def run_fudge(config: dict, generator: GPT2Generator | None = None) -> pd.DataFrame:
    """Generate texts with FUDGE at every strength in ``config["fudge"]["strengths"]``.

    Uses exactly the same prompts and seeds as the baselines, so the methods
    are compared on equal terms.

    Args:
        config: Settings loaded from ``configs/config.yaml``.
        generator: An already loaded GPT-2 (loaded here if None).

    Returns:
        A table with one row per text: method (e.g. "fudge_l2"), prompt,
        seed, text. Not scored yet: see :func:`score`.
    """
    device = get_device()
    generator = generator or GPT2Generator(config["model"]["name"], device)
    cfg = config["fudge"]
    judge = load_judge(cfg["judge_path"], len(generator.tokenizer), device,
                       emb_dim=cfg["emb_dim"], hidden_dim=cfg["hidden_dim"])
    gen = config["generation"]

    rows = []
    for strength in cfg["strengths"]:
        for prompt in config["prompts"]:
            for seed in config["seeds"]:
                text = fudge_generate(generator, judge, prompt, seed,
                                      max_new_tokens=gen["max_new_tokens"],
                                      top_k=gen["top_k"], strength=strength,
                                      temperature=gen["temperature"])
                rows.append({"method": f"fudge_l{strength:g}", "prompt": prompt,
                             "seed": seed, "text": text})
    return pd.DataFrame(rows)


def load_steering_models(config: dict, generator: GPT2Generator) -> dict:
    """Load the trained FUDGE judges and PPLM discriminator.

    Returns:
        ``{"pos_judge", "food_judge", "disc", "food_ids"}``.
    """
    device = generator.device
    tok = generator.tokenizer
    f, p = config["fudge"], config["pplm"]
    sizes = {"emb_dim": f["emb_dim"], "hidden_dim": f["hidden_dim"]}
    return {
        "pos_judge": load_judge(f["judge_path"], len(tok), device, **sizes),
        "food_judge": load_judge(f["topic_judge_path"], len(tok), device, **sizes),
        "disc": load_discriminator(p["discriminator_path"],
                                   generator.model.config.n_embd, device),
        "food_ids": bow_token_ids(tok, FOOD_WORDS),
    }


def build_methods(config: dict, generator: GPT2Generator, models: dict) -> dict:
    """Every generation method, as a function ``(prompt, seed) -> continuation``.

    * ``plain_gpt2``, ``prompt_prefix``: the two baselines.
    * ``fudge``: FUDGE, positive judge, λ = ``combo_strength``.
    * ``fudge+prefix``: the same, with "Positive review: " in front for GPT-2 only.
    * ``pplm_s<stepsize>``: PPLM with the sentiment discriminator.
    * ``prefix_pos+food``: prompt prefix "Positive review about the food: ".
    * ``fudge_pos+food``: FUDGE with the positive judge AND the food judge.
    * ``pplm_pos+food``: PPLM with the discriminator AND a food bag of words.

    Args:
        config: Settings loaded from ``configs/config.yaml``.
        generator: A loaded GPT-2.
        models: Output of :func:`load_steering_models`.

    Returns:
        A dict from method name to function, in the order above.
    """
    f, p, gen = config["fudge"], config["pplm"], config["generation"]
    pos_judge, food_judge = models["pos_judge"], models["food_judge"]
    disc, food_ids = models["disc"], models["food_ids"]
    lam = f["combo_strength"]
    pplm_kw = {"max_new_tokens": gen["max_new_tokens"], "top_k": gen["top_k"],
               "num_iterations": p["num_iterations"], "gamma": p["gamma"],
               "kl_scale": p["kl_scale"], "gm_scale": p["gm_scale"]}
    fudge_kw = {"max_new_tokens": gen["max_new_tokens"], "top_k": gen["top_k"],
                "temperature": gen["temperature"]}

    methods = {
        "plain_gpt2": lambda pr, sd: generate_plain(generator, pr, sd, gen),
        "prompt_prefix": lambda pr, sd: generate_with_prefix(
            generator, pr, config["prompt_prefix"], sd, gen),
        "fudge": lambda pr, sd: fudge_generate(generator, pos_judge, pr, sd,
                                               strength=lam, **fudge_kw),
        "fudge+prefix": lambda pr, sd: fudge_generate(
            generator, pos_judge, pr, sd, strength=lam,
            gpt2_prefix=config["prompt_prefix"], **fudge_kw),
    }
    for step in p["stepsizes"]:
        methods[f"pplm_s{step:g}"] = (lambda st: lambda pr, sd: pplm_generate(
            generator, pr, sd, discriminator=disc, stepsize=st, **pplm_kw))(step)
    methods.update({
        "prefix_pos+food": lambda pr, sd: generate_with_prefix(
            generator, pr, config["topic"]["prompt_prefix"], sd, gen),
        "fudge_pos+food": lambda pr, sd: fudge_generate(
            generator, pos_judge, pr, sd, strength=lam,
            extra_judges=[(food_judge, f["topic_strength"])], **fudge_kw),
        "pplm_pos+food": lambda pr, sd: pplm_generate(
            generator, pr, sd, discriminator=disc, bow_ids=food_ids,
            stepsize=p["topic_stepsize"], **pplm_kw),
    })
    return methods


def generate_all(methods: dict, prompts: list[str], seeds: list[int]) -> pd.DataFrame:
    """Run every method on every prompt and seed.

    Returns:
        A table with one row per text: method, prompt, seed, text.
    """
    rows = []
    for name, method in methods.items():
        print(f"Generating: {name}", flush=True)
        for prompt in prompts:
            for seed in seeds:
                rows.append({"method": name, "prompt": prompt, "seed": seed,
                             "text": method(prompt, seed)})
    return pd.DataFrame(rows)


def run_all_methods(config: dict, generator: GPT2Generator | None = None) -> pd.DataFrame:
    """Generate texts with every method, on the config's prompts and seeds.

    See :func:`build_methods` for the list of methods.

    Args:
        config: Settings loaded from ``configs/config.yaml``.
        generator: An already loaded GPT-2 (loaded here if None).

    Returns:
        A table with one row per text: method, prompt, seed, text.
    """
    generator = generator or GPT2Generator(config["model"]["name"], get_device())
    methods = build_methods(config, generator, load_steering_models(config, generator))
    return generate_all(methods, config["prompts"], config["seeds"])


def score(df: pd.DataFrame, config: dict, with_perplexity: bool = True) -> pd.DataFrame:
    """Add the judge's label, its confidence and (optionally) perplexity.

    Args:
        df: Table with ``prompt`` and ``text`` columns.
        config: Settings loaded from ``configs/config.yaml``.
        with_perplexity: Also compute fluency with GPT-2 medium (slower).

    Returns:
        The same table with ``label``, ``confidence`` (and ``perplexity``).
    """
    device = get_device()
    df = df.copy()
    judge = SentimentJudge(config["evaluation"]["sentiment_model"], device)
    predictions = judge.score((df["prompt"] + df["text"]).tolist())
    df["label"] = [p["label"] for p in predictions]
    df["confidence"] = [p["score"] for p in predictions]
    if with_perplexity:
        scorer = PerplexityScorer(config["evaluation"]["perplexity_model"], device)
        df["perplexity"] = [scorer.perplexity(p, t) for p, t in zip(df["prompt"], df["text"])]
    return df


def summarize(df: pd.DataFrame, target: str) -> pd.DataFrame:
    """Compute one line of metrics per method.

    Args:
        df: Scored texts (output of :func:`run_baselines` or :func:`score`).
        target: The sentiment we wanted, e.g. "POSITIVE".

    Returns:
        A table with control accuracy, distinct-1/2 and food rate for each
        method (plus median perplexity if the texts were scored for it).
    """
    summary = []
    for method, group in df.groupby("method", sort=False):
        texts = group["text"].tolist()
        summary.append({
            "method": method,
            "n_texts": len(group),
            "control_accuracy": control_accuracy(group["label"].tolist(), target),
            "distinct_1": distinct_n(texts, 1),
            "distinct_2": distinct_n(texts, 2),
            "food_rate": topic_rate(texts),
        })
        if "perplexity" in group:
            # The median is used because a single odd text can have a huge
            # perplexity and would dominate an average.
            summary[-1]["perplexity_median"] = group["perplexity"].median()
    return pd.DataFrame(summary)


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Run the baselines (and FUDGE).")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--fudge", action="store_true",
                        help="also run FUDGE and compute perplexity for every method")
    parser.add_argument("--all", action="store_true",
                        help="run PPLM, FUDGE + prefix and the positive + food methods")
    args = parser.parse_args()

    config = load_config(args.config)
    out_dir = Path(config["output_dir"])
    out_dir.mkdir(exist_ok=True)

    if args.all:
        df = score(run_all_methods(config), config)
        df.to_csv(out_dir / "all_methods.csv", index=False)
    elif not args.fudge:
        df = run_baselines(config)
        df.to_csv(out_dir / "baselines.csv", index=False)
    else:
        baselines = run_baselines(config)[["method", "prompt", "seed", "text"]]
        df = score(pd.concat([baselines, run_fudge(config)], ignore_index=True), config)
        df.to_csv(out_dir / "fudge.csv", index=False)
    print(summarize(df, config["target_sentiment"]).to_string(index=False))


if __name__ == "__main__":
    main()
