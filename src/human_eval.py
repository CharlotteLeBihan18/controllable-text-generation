"""A small blind human evaluation of the main methods.

Usage (from the repository root, after ``--part main`` and ``--part pplm``
of ``src/experiments.py``):

    python -m src.human_eval sheet      # results/human_eval_sheet.csv + _key.csv
    python -m src.human_eval analyze    # after the sheet has been filled in

``sheet`` picks 10 (prompt, seed) pairs at random and takes the text that
each of 5 methods wrote for them (plain GPT-2, prompt prefix, FUDGE,
FUDGE + prefix, PPLM): 50 texts, shuffled, with the method hidden. The rater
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


def make_sheet(texts: pd.DataFrame, n_pairs: int = 10, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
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
    for column in ("fluency", "positive", "review"):
        df[column] = pd.to_numeric(df[column])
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
    command = sys.argv[1] if len(sys.argv) > 1 else "sheet"
    if command == "sheet":
        texts = pd.concat([pd.read_csv(RESULTS / "main.csv"),
                           pd.read_csv(RESULTS / "main_pplm.csv")])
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
