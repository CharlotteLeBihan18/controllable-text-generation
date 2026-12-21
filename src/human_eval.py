"""A small blind human evaluation of the main methods.

Usage (from the repository root, on a GPU, with the trained judges in
``checkpoints/``):

    python -m src.human_eval sheet      # results/human_eval_sheet.csv + _key.csv
    python -m src.human_eval analyze    # after the sheet has been filled in

``sheet`` picks 10 (prompt, seed) pairs at random from the main experiment
and generates the text that each of 5 methods writes for them (plain GPT-2,
prompt prefix, FUDGE, FUDGE + prefix, PPLM). Generation is seeded, so these
are the same texts as in the 200-text run. 50 texts, shuffled, with the
method hidden. The rater
fills three columns for each text:

* ``fluency``: 1 (broken) to 5 (reads like a person wrote it);
* ``positive``: 1 if the text is a positive opinion, else 0;
* ``review``: 1 if it reads as a restaurant / hotel review, else 0 (off-domain
  drift, the main failure in the error analysis).

``analyze`` joins the ratings with the hidden key and reports, per method,
the mean of each rating with a 95% bootstrap interval; how often the
automatic sentiment judge agrees with the human (accuracy and Cohen's κ);
and the Spearman correlation between human fluency and perplexity.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.significance import bootstrap_ci

RESULTS = Path("results")
METHODS = ["plain_gpt2", "prompt_prefix", "fudge", "fudge+prefix", "pplm_s0.02"]


def generate_texts(config: dict, n_pairs: int = 10, seed: int = 0) -> pd.DataFrame:
    """Generate and score the texts of the 5 methods for ``n_pairs`` random
    (prompt, seed) pairs of the main experiment."""
    from models.baseline import GPT2Generator
    from models.utils import get_device
    from src.inference import build_methods, generate_all, load_steering_models, score

    exp = config["experiments"]
    rng = np.random.default_rng(seed)
    pairs = [(p, s) for p in exp["prompts"] for s in exp["main_seeds"]]
    chosen = [pairs[i] for i in rng.choice(len(pairs), n_pairs, replace=False)]
    generator = GPT2Generator(config["model"]["name"], get_device())
    methods = build_methods(config, generator, load_steering_models(config, generator))
    frames = [generate_all({m: methods[m] for m in METHODS}, [p], [s]) for p, s in chosen]
    return score(pd.concat(frames, ignore_index=True), config)


def make_sheet(texts: pd.DataFrame, n_pairs: int = 10,
               seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the blind rating sheet and its hidden key.

    Args:
        texts: Scored texts with ``method, prompt, seed, text, label, perplexity``.
        n_pairs: Number of (prompt, seed) pairs; each gives one text per method.
        seed: Random seed for the choice of pairs and the shuffling.

    Returns:
        ``(sheet, key)``. Both have an ``id`` column; only the key names the method.
    """
    texts = texts[texts["method"].isin(METHODS)]
    pairs = texts[["prompt", "seed"]].drop_duplicates().sample(n_pairs, random_state=seed)
    chosen = texts.merge(pairs, on=["prompt", "seed"])
    chosen = chosen.sample(frac=1, random_state=seed).reset_index(drop=True)
    chosen["id"] = np.arange(1, len(chosen) + 1)
    sheet = chosen[["id", "prompt", "text"]].copy()
    for column in ("fluency", "positive", "review"):
        sheet[column] = ""
    key = chosen[["id", "method", "prompt", "seed", "label", "perplexity"]]
    return sheet, key


def cohen_kappa(a: np.ndarray, b: np.ndarray) -> float:
    """Cohen's κ for two binary raters."""
    observed = (a == b).mean()
    expected = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float((observed - expected) / (1 - expected)) if expected < 1 else 1.0


def analyze(sheet: pd.DataFrame, key: pd.DataFrame) -> dict[str, pd.DataFrame | float]:
    """Per-method human ratings and agreement with the automatic metrics.

    Args:
        sheet: The filled sheet (``id, fluency, positive, review``).
        key: The hidden key from :func:`make_sheet`.

    Returns:
        ``{"per_method": table, "judge_accuracy", "judge_kappa", "fluency_spearman"}``.
    """
    df = key.merge(sheet[["id", "fluency", "positive", "review"]], on="id")
    yes_no = {"yes": 1, "y": 1, "no": 0, "n": 0}
    for column in ("fluency", "positive", "review"):
        df[column] = pd.to_numeric(df[column].map(
            lambda v: yes_no.get(str(v).strip().lower(), v)))
    rows = []
    for method in METHODS:
        g = df[df["method"] == method]
        row = {"method": method, "n": len(g)}
        for column in ("fluency", "positive", "review"):
            est, lo, hi = bootstrap_ci(g[column].to_numpy(float))
            row[column] = f"{est:.2f} [{lo:.2f}–{hi:.2f}]"
        row["judge_positive"] = round((g["label"] == "POSITIVE").mean(), 2)
        row["median_perplexity"] = round(g["perplexity"].median(), 1)
        rows.append(row)
    judge = (df["label"] == "POSITIVE").astype(int).to_numpy()
    human = df["positive"].astype(int).to_numpy()
    return {
        "per_method": pd.DataFrame(rows),
        "judge_accuracy": float((judge == human).mean()),
        "judge_kappa": cohen_kappa(judge, human),
        "fluency_spearman": float(df["fluency"].rank().corr(df["perplexity"].rank())),  # Spearman
    }


def main() -> None:
    """Command line: ``sheet`` (default) builds the blind rating sheet,
    ``analyze`` scores it once it has been filled in."""
    command = sys.argv[1] if len(sys.argv) > 1 else "sheet"
    if command == "sheet":
        from models.utils import load_config

        RESULTS.mkdir(exist_ok=True)
        texts = generate_texts(load_config("configs/config.yaml"))
        texts.to_csv(RESULTS / "human_eval_texts.csv", index=False)
        sheet, key = make_sheet(texts)
        sheet.to_csv(RESULTS / "human_eval_sheet.csv", index=False)
        key.to_csv(RESULTS / "human_eval_key.csv", index=False)
        print(f"Wrote {len(sheet)} texts to results/human_eval_sheet.csv")
    else:
        result = analyze(pd.read_csv(RESULTS / "human_eval_sheet.csv"),
                         pd.read_csv(RESULTS / "human_eval_key.csv"))
        print(result["per_method"].to_string(index=False))
        print(f"Judge vs human on 'positive': accuracy {result['judge_accuracy']:.2f}, "
              f"Cohen's kappa {result['judge_kappa']:.2f}")
        print(f"Spearman(human fluency, perplexity) = {result['fluency_spearman']:.2f}")


if __name__ == "__main__":
    main()
