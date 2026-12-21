"""Metrics used to compare generation methods.

Week 1 metrics:

* **Control accuracy**: share of generated texts that an independent
  sentiment classifier (the "judge") labels with the target sentiment.
  This measures *control*: did we get the sentiment we asked for?
* **Distinct-n**: share of unique n-grams among all n-grams. Low values mean
  the text repeats itself. This is a cheap check for *degeneration*.

Fluency (perplexity) will be added when FUDGE is in place.
"""

from __future__ import annotations

from typing import Any


class SentimentJudge:
    """A ready-made sentiment classifier used to score generated texts.

    It is a *different* model from the one we will use to steer generation,
    so a method cannot "cheat" by fooling its own classifier.
    """

    def __init__(self, model_name: str, device: str = "cpu") -> None:
        """Load the classifier through a Hugging Face pipeline.

        Args:
            model_name: Name of the classifier on the Hugging Face Hub.
            device: "cuda" or "cpu".
        """
        from transformers import pipeline  # imported here so tests run without it

        self.classifier = pipeline(
            "sentiment-analysis",
            model=model_name,
            device=0 if device == "cuda" else -1,  # pipeline wants a GPU index
        )

    def score(self, texts: list[str]) -> list[dict[str, Any]]:
        """Label each text.

        Args:
            texts: The texts to classify.

        Returns:
            One dict per text, e.g. ``{"label": "POSITIVE", "score": 0.98}``,
            where ``score`` is the judge's confidence in that label.
        """
        # truncation=True cuts texts longer than the model's 512-token limit.
        return self.classifier(texts, truncation=True)


def control_accuracy(labels: list[str], target: str) -> float:
    """Fraction of texts whose predicted label equals ``target``.

    Args:
        labels: Predicted labels, e.g. ["POSITIVE", "NEGATIVE", ...].
        target: The sentiment we wanted, e.g. "POSITIVE".

    Returns:
        A number between 0 and 1 (0.0 for an empty list).
    """
    if not labels:
        return 0.0
    return sum(label == target for label in labels) / len(labels)


def distinct_n(texts: list[str], n: int = 2) -> float:
    """Distinct-n (Li et al., 2016): unique n-grams / total n-grams.

    All texts are pooled together. Words are split on whitespace and
    lower-cased, which is crude but enough to spot repetition.

    Args:
        texts: Generated texts.
        n: Size of the n-grams (1 = single words, 2 = word pairs, ...).

    Returns:
        A number between 0 and 1. Closer to 1 means more diverse text.
    """
    ngrams: list[tuple[str, ...]] = []
    for text in texts:
        words = text.lower().split()
        # zip(words, words[1:], ...) slides a window of size n over the words.
        ngrams.extend(zip(*(words[i:] for i in range(n))))
    if not ngrams:
        return 0.0
    return len(set(ngrams)) / len(ngrams)
