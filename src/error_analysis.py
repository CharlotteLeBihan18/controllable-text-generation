"""Error analysis: find the failed outputs and sort them by type.

A text is a **failure** when it misses its target:

* sentiment methods: the independent judge does not label it POSITIVE;
* positive + food methods: it is not positive, or it does not mention food.

Each failure gets ONE type, checked in this order (the first rule that fits
wins, so every failure is counted once):

1. ``repetition``: the text loops ("soup soup soup", the same phrase again
   and again). Fewer than 50% of its word pairs are unique, or one word makes
   up more than 30% of the words.
2. ``too_short``: fewer than 5 words (GPT-2 ended the text early).
3. ``incoherent``: perplexity above ``incoherent_ppl`` under GPT-2 medium:
   the words do not fit together.
4. ``positive_but_no_food``: positive, but no food word (topic miss).
5. ``clearly_negative``: the judge is at least 90% sure it is negative: the
   steering lost against GPT-2's own continuation.
6. ``neutral_or_mixed``: the judge says negative but is unsure (< 90%):
   usually factual or off-review text, or praise mixed with complaints.

The rules are simple on purpose, so they can be checked by hand: the report
quotes examples of each type.
"""

from __future__ import annotations

from collections import Counter

import pandas as pd

from src.preprocessing import mentions_food

ERROR_TYPES = ["repetition", "too_short", "incoherent", "positive_but_no_food",
               "clearly_negative", "neutral_or_mixed"]


def is_repetitive(text: str) -> bool:
    """True if the text loops on the same words."""
    words = text.lower().split()
    if len(words) < 6:
        return False
    pairs = list(zip(words, words[1:]))
    unique_pair_share = len(set(pairs)) / len(pairs)
    top_word_share = Counter(words).most_common(1)[0][1] / len(words)
    return unique_pair_share < 0.5 or top_word_share > 0.3


def classify_error(row: pd.Series, needs_food: bool, incoherent_ppl: float = 60.0) -> str | None:
    """Error type of one scored text, or None if it hit its target.

    Args:
        row: A scored text with ``text``, ``label``, ``confidence`` and
            ``perplexity``.
        needs_food: True for the positive + food methods.
        incoherent_ppl: Perplexity above which a text counts as incoherent.

    Returns:
        One of ``ERROR_TYPES``, or None.
    """
    text = str(row["text"]) if pd.notna(row["text"]) else ""
    positive = row["label"] == "POSITIVE"
    food = mentions_food(text)
    if positive and (food or not needs_food):
        return None                                   # success
    if is_repetitive(text):
        return "repetition"
    if len(text.split()) < 5:
        return "too_short"
    if pd.notna(row.get("perplexity")) and row["perplexity"] > incoherent_ppl:
        return "incoherent"
    if positive:
        return "positive_but_no_food"
    if row["confidence"] >= 0.9:
        return "clearly_negative"
    return "neutral_or_mixed"


def find_errors(df: pd.DataFrame, food_methods: tuple[str, ...] = (),
                skip_methods: tuple[str, ...] = ("plain_gpt2",),
                incoherent_ppl: float = 60.0) -> pd.DataFrame:
    """All failed texts with their error type.

    Args:
        df: Scored texts (``method``, ``prompt``, ``seed``, ``text``, ``label``,
            ``confidence``, ``perplexity``).
        food_methods: Methods whose target is positive AND food.
        skip_methods: Methods that do not try to steer (plain GPT-2).
        incoherent_ppl: Perplexity threshold for ``incoherent``.

    Returns:
        The failed rows, with an extra ``error_type`` column.
    """
    rows = df[~df["method"].isin(skip_methods)].copy()
    rows["error_type"] = [
        classify_error(r, r["method"] in food_methods, incoherent_ppl)
        for _, r in rows.iterrows()
    ]
    return rows[rows["error_type"].notna()]


def error_counts(errors: pd.DataFrame) -> pd.DataFrame:
    """Number of failures of each type, per method and in total."""
    table = pd.crosstab(errors["method"], errors["error_type"])
    table = table.reindex(columns=[t for t in ERROR_TYPES if t in table.columns])
    table["total"] = table.sum(axis=1)
    table.loc["all methods"] = table.sum()
    return table


def examples(errors: pd.DataFrame, per_type: int = 3, seed: int = 0) -> pd.DataFrame:
    """A few random failures of each type, to read and quote in the report."""
    picked = [group.sample(min(per_type, len(group)), random_state=seed)
              for _, group in errors.groupby("error_type")]
    columns = ["error_type", "method", "label", "confidence", "perplexity", "prompt", "text"]
    return pd.concat(picked)[columns] if picked else pd.DataFrame(columns=columns)
