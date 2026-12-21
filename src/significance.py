"""Confidence intervals and significance tests for comparing methods.

With a few hundred texts per method, a difference of a few points can be
pure luck. Two tools tell luck and real effects apart:

* **Bootstrap confidence interval**: resample the texts with replacement many
  times, recompute the metric each time, and keep the middle 95% of the
  values. If we re-ran the experiment, the metric would usually land there.

* **Paired permutation test**: every method is run on the SAME prompts and
  seeds, so texts can be paired (method A's text for prompt p and seed s vs
  method B's). If the two methods were equally good, swapping A and B inside
  a pair would not matter. We swap at random many times and count how often
  the difference is at least as large as the one we observed: that share is
  the p-value. p < 0.05 = unlikely to be luck.
"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
import pandas as pd


def bootstrap_ci(values: Sequence[float] | np.ndarray, stat: Callable = np.mean,
                 n_boot: int = 10000,
                 alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float]:
    """Point estimate and (1 - alpha) bootstrap confidence interval.

    Args:
        values: One number per text (e.g. 1 if positive, else 0).
        stat: The metric, e.g. ``np.mean`` or ``np.median``.
        n_boot: Number of resamples.
        alpha: 0.05 gives a 95% interval.
        seed: Random seed, so the interval is reproducible.

    Returns:
        ``(estimate, low, high)``.
    """
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    boots = np.apply_along_axis(stat, 1, values[idx])
    low, high = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return float(stat(values)), float(low), float(high)


def paired_permutation_test(a: Sequence[float] | np.ndarray,
                            b: Sequence[float] | np.ndarray,
                            n_perm: int = 10000, seed: int = 0) -> float:
    """Two-sided p-value for "methods A and B have the same mean".

    Args:
        a, b: One number per text, paired: ``a[i]`` and ``b[i]`` come from
            the same prompt and seed.
        n_perm: Number of random swaps.
        seed: Random seed.

    Returns:
        The p-value (between 0 and 1).
    """
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    observed = abs(diff.mean())
    rng = np.random.default_rng(seed)
    # Swapping A and B inside a pair flips the sign of its difference.
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(diff)))
    null = np.abs((signs * diff).mean(axis=1))
    # +1 on both sides: the observed assignment is one of the possibilities.
    return float((np.sum(null >= observed) + 1) / (n_perm + 1))


def ci_table(df: pd.DataFrame, metrics: dict[str, tuple[str, Callable]],
             n_boot: int = 10000) -> pd.DataFrame:
    """One line per method with a 95% bootstrap interval for each metric.

    Args:
        df: Scored texts with a ``method`` column.
        metrics: ``{name: (column, stat)}``, e.g.
            ``{"positive": ("is_positive", np.mean)}``.
        n_boot: Number of resamples.

    Returns:
        Columns ``method``, ``n`` and, per metric, ``<name>`` and
        ``<name>_ci`` (formatted "low–high").
    """
    rows = []
    for method, group in df.groupby("method", sort=False):
        row = {"method": method, "n": len(group)}
        for name, (column, stat) in metrics.items():
            est, low, high = bootstrap_ci(group[column], stat, n_boot)
            row[name] = round(est, 3)
            row[f"{name}_ci"] = f"{low:.3f}–{high:.3f}"
        rows.append(row)
    return pd.DataFrame(rows)


def compare_to(df: pd.DataFrame, column: str, reference: str,
               n_perm: int = 10000) -> pd.DataFrame:
    """Paired test of every method against ``reference`` on one metric.

    Args:
        df: Scored texts with ``method``, ``prompt`` and ``seed`` columns.
        column: The per-text metric, e.g. ``is_positive``.
        reference: The method to compare with, e.g. ``prompt_prefix``.
        n_perm: Number of random swaps.

    Returns:
        Columns ``method``, ``difference`` (method - reference) and ``p_value``.
    """
    wide = df.pivot_table(index=["prompt", "seed"], columns="method",
                          values=column, aggfunc="first")
    rows = []
    for method in df["method"].unique():
        if method == reference:
            continue
        pair = wide[[method, reference]].dropna()
        rows.append({
            "method": method,
            "difference": round(float((pair[method] - pair[reference]).mean()), 3),
            "p_value": round(paired_permutation_test(pair[method], pair[reference], n_perm), 4),
        })
    return pd.DataFrame(rows)
