"""Run the week 1 baselines and score them.

Usage (from the repository root):

    python -m src.inference --config configs/config.yaml

For every prompt and every seed in the config, the script generates one
text with each baseline, scores it with the sentiment judge, saves all texts
to ``results/baselines.csv`` and prints a summary table.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from models.baseline import GPT2Generator, generate_plain, generate_with_prefix
from models.utils import get_device, load_config
from src.evaluation import SentimentJudge, control_accuracy, distinct_n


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


def summarize(df: pd.DataFrame, target: str) -> pd.DataFrame:
    """Compute one line of metrics per method.

    Args:
        df: Output of :func:`run_baselines`.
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
    return pd.DataFrame(summary)


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Run the GPT-2 baselines.")
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    df = run_baselines(config)

    out_dir = Path(config["output_dir"])
    out_dir.mkdir(exist_ok=True)
    df.to_csv(out_dir / "baselines.csv", index=False)
    print(summarize(df, config["target_sentiment"]).to_string(index=False))


if __name__ == "__main__":
    main()
