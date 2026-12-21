"""Metrics used to compare generation methods.

Week 1 metrics:

* **Control accuracy**: share of generated texts that an independent
  sentiment classifier (the "judge") labels with the target sentiment.
  This measures *control*: did we get the sentiment we asked for?
* **Distinct-n**: share of unique n-grams among all n-grams. Low values mean
  the text repeats itself. This is a cheap check for *degeneration*.

* **Topic rate**: share of generated continuations that mention food
  (at least one word from ``FOOD_WORDS``). Measures the second control.

Week 2 metric:

* **Perplexity**: how surprised a *bigger* language model (GPT-2 medium) is
  by the generated text. Lower = more fluent, natural text. Steering can push
  GPT-2 towards odd words, so this checks the *quality* side of the trade-off.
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


def topic_rate(texts: list[str]) -> float:
    """Share of texts that mention food (see ``src/preprocessing.FOOD_WORDS``).

    Args:
        texts: Generated continuations (without the prompt, so a prompt such
            as "The food at this place" does not count).

    Returns:
        A number between 0 and 1 (0.0 for an empty list).
    """
    from src.preprocessing import mentions_food

    if not texts:
        return 0.0
    return sum(mentions_food(t) for t in texts) / len(texts)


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


class PerplexityScorer:
    """Measures fluency with a language model that did not write the texts.

    We use GPT-2 medium (355M) rather than the GPT-2 small that generated the
    texts, so a method is not rewarded just for copying its own generator.
    """

    def __init__(self, model_name: str = "gpt2-medium", device: str = "cpu") -> None:
        """Load the scoring model.

        Args:
            model_name: Name of the language model on the Hugging Face Hub.
            device: "cuda" or "cpu".
        """
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name).to(device).eval()

    def perplexity(self, prompt: str, continuation: str) -> float:
        """Perplexity of ``continuation`` given ``prompt``.

        Perplexity = exp(average negative log-probability per token). Only the
        continuation's tokens are counted: the prompt is the same for every
        method, so it would only blur the comparison.

        Args:
            prompt: The text the generator started from.
            continuation: The generated text.

        Returns:
            A positive number. Lower = more fluent.
        """
        import torch

        prompt_ids = self.tokenizer(prompt, return_tensors="pt")["input_ids"]
        full_ids = self.tokenizer(prompt + continuation, return_tensors="pt")["input_ids"]
        full_ids = full_ids.to(self.device)
        labels = full_ids.clone()
        labels[:, :prompt_ids.shape[1]] = -100   # -100 = "ignore this token in the loss"
        if (labels != -100).sum() == 0:          # empty continuation: nothing to score
            return float("nan")
        with torch.no_grad():
            loss = self.model(full_ids, labels=labels).loss   # average negative log-prob
        return float(torch.exp(loss))
