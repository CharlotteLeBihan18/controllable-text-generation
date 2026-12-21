"""Run the baselines and FUDGE, then score them.

Usage (from the repository root):

    python -m src.inference --config configs/config.yaml             # baselines only
    python -m src.inference --config configs/config.yaml --fudge     # + FUDGE

``--fudge`` needs a trained judge (``python -m src.training``).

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
from models.utils import get_device, load_config
from src.evaluation import PerplexityScorer, SentimentJudge, control_accuracy, distinct_n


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
        A table with control accuracy and distinct-1/2 for each method.
    """
    summary = []
    for method, group in df.groupby("method"):
        texts = group["text"].tolist()
        summary.append({
            "method": method,
            "n_texts": len(group),
            "control_accuracy": control_accuracy(group["label"].tolist(), target),
            "distinct_1": distinct_n(texts, 1),
            "distinct_2": distinct_n(texts, 2),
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
    args = parser.parse_args()

    config = load_config(args.config)
    out_dir = Path(config["output_dir"])
    out_dir.mkdir(exist_ok=True)

    if not args.fudge:
        df = run_baselines(config)
        df.to_csv(out_dir / "baselines.csv", index=False)
    else:
        baselines = run_baselines(config)[["method", "prompt", "seed", "text"]]
        df = score(pd.concat([baselines, run_fudge(config)], ignore_index=True), config)
        df.to_csv(out_dir / "fudge.csv", index=False)
    print(summarize(df, config["target_sentiment"]).to_string(index=False))


if __name__ == "__main__":
    main()
