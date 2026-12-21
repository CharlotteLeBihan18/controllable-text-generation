"""Build the training data for the FUDGE judge from Yelp reviews.

The judge must learn to answer: "given the beginning of a text, how likely is
the *finished* text to be positive?". So every prefix of a review gets the
label of the whole review:

    "The"                       -> positive
    "The food"                  -> positive
    "The food was"              -> positive
    "The food was amazing ..."  -> positive

We do not have to cut the reviews into prefixes by hand: the judge reads
left to right and makes a guess after every token, so one review already
gives one training example per prefix (see ``models/advanced.py``).

The reviews are tokenized with **GPT-2's tokenizer**. During generation the
judge scores GPT-2's candidate tokens directly, so both models must split text
into the same tokens.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:   # only for type hints
    import torch
    from transformers import PreTrainedTokenizerBase

# Words that show a text is about FOOD, used for the second control (topic).
# Sentiment words such as "delicious" or "tasty" are left out on purpose,
# so the topic control does not secretly measure sentiment too.
FOOD_WORDS = [
    "food", "pizza", "burger", "burgers", "sushi", "chicken", "steak", "salad",
    "pasta", "sandwich", "fries", "taco", "tacos", "noodles", "soup", "rice",
    "dessert", "cake", "bread", "cheese", "meat", "fish", "beef", "pork",
    "shrimp", "flavor", "dish", "dishes", "menu", "meal", "breakfast", "lunch",
    "dinner", "brunch", "coffee", "wine", "beer", "appetizer", "sauce",
    "spicy", "eggs", "bacon", "chocolate", "curry", "ramen",
]
_FOOD_RE = re.compile(r"\b(" + "|".join(sorted(set(FOOD_WORDS))) + r")\b", re.IGNORECASE)


def mentions_food(text: str) -> bool:
    """True if ``text`` contains at least one word from ``FOOD_WORDS``."""
    return _FOOD_RE.search(text) is not None


def load_reviews(csv_path: str | Path) -> pd.DataFrame:
    """Read the Yelp sample saved by ``data/scripts/download_data.py``.

    Args:
        csv_path: Path to the CSV file (columns ``label`` and ``text``).

    Returns:
        A table with a ``text`` column and a ``label`` column
        (0 = negative, 1 = positive). Empty reviews are dropped.
    """
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=["text"])
    # Yelp reviews contain literal "\n" sequences for line breaks; use spaces.
    df["text"] = df["text"].str.replace("\\n", " ", regex=False).str.strip()
    return df[df["text"].str.len() > 0].reset_index(drop=True)


def tokenize_reviews(texts: list[str], labels: list[int],
                     tokenizer: PreTrainedTokenizerBase,
                     max_length: int = 64) -> dict[str, torch.Tensor]:
    """Turn reviews into fixed-size tensors of GPT-2 token ids.

    Only the first ``max_length`` tokens of each review are kept. That is
    enough: our generated texts are about 45 tokens long, and the judge only
    ever has to read texts of that length.

    Args:
        texts: The reviews.
        labels: 0 (negative) or 1 (positive), one per review.
        tokenizer: GPT-2's tokenizer, with ``pad_token`` set.
        max_length: Number of tokens kept per review.

    Returns:
        A dict with
        ``input_ids`` (n_reviews, max_length): token ids, padded at the end;
        ``mask`` (n_reviews, max_length): 1 for a real token, 0 for padding;
        ``labels`` (n_reviews,): 0.0 or 1.0.
    """
    import torch  # here, not at the top, so the food-word tests run without PyTorch

    enc = tokenizer(texts, truncation=True, max_length=max_length,
                    padding="max_length", return_tensors="pt")
    return {
        "input_ids": enc["input_ids"],
        "mask": enc["attention_mask"],
        "labels": torch.tensor(labels, dtype=torch.float),
    }
