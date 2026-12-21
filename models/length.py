"""Length control: make the continuation end close to a target length.

GPT-2 has no notion of length. Cutting it at a fixed number of tokens gives
the right length but usually stops mid-sentence. Here the length target is
a third constraint, applied on GPT-2's next-token log-probabilities, so it
combines with FUDGE's judges (``fudge_generate(..., target_length=n)``):

1. Before ``target`` tokens, the text is not allowed to end: the
   end-of-text and line-break tokens are banned.
2. From ``target`` tokens on, every token that ends a sentence
   ("." "!" "?", also followed by a quote or bracket, and line breaks) gets a
   bonus that grows by ``end_bonus`` for each token past the target, so the
   text is pushed more and more strongly to finish its sentence.
3. Generation stops at the first sentence end after the target (or at a hard
   limit of ``target + slack`` tokens).

So the text is never shorter than the target and usually only a few tokens
longer, and it ends with a complete sentence.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:   # only for type hints
    from transformers import PreTrainedTokenizerBase

_END_CHARS = (".", "!", "?")
_CLOSERS = ('"', "'", ")", "”", "’")


def _is_sentence_end(token: str) -> bool:
    """True for tokens like ".", "!", "?", '."', "?)" and "...", or a line break."""
    text = token.strip(" ")
    if "\n" in token:
        return True
    text = text.rstrip("".join(_CLOSERS))
    return bool(text) and text.endswith(_END_CHARS) and not any(c.isalnum() for c in text)


def sentence_end_ids(tokenizer: PreTrainedTokenizerBase) -> torch.Tensor:
    """Ids of every vocabulary token that finishes a sentence."""
    ids = [i for i in range(len(tokenizer))
           if _is_sentence_end(tokenizer.decode([i]))]
    return torch.tensor(ids, dtype=torch.long)


def stop_ids(tokenizer: PreTrainedTokenizerBase) -> torch.Tensor:
    """Ids that would end the text too early: end-of-text and line breaks."""
    ids = [i for i in range(len(tokenizer)) if "\n" in tokenizer.decode([i])]
    if tokenizer.eos_token_id is not None:
        ids.append(tokenizer.eos_token_id)
    return torch.tensor(sorted(set(ids)), dtype=torch.long)


def adjust_for_length(log_probs: torch.Tensor, step: int, target: int,
                      enders: torch.Tensor, stoppers: torch.Tensor,
                      end_bonus: float = 1.0) -> torch.Tensor:
    """Apply the length rule to GPT-2's next-token log-probabilities.

    Args:
        log_probs: Shape (vocab,), GPT-2's log-probabilities for the next token.
        step: How many tokens have been generated so far.
        target: The target length, in tokens.
        enders: Ids from ``sentence_end_ids``.
        stoppers: Ids from ``stop_ids``.
        end_bonus: Growth of the sentence-end bonus per token past the target.

    Returns:
        A new tensor of adjusted scores (not normalised; top-k and softmax
        come after, so normalising is unnecessary).
    """
    scores = log_probs.clone()
    if step < target:
        scores[stoppers] = float("-inf")
    else:
        scores[enders] += end_bonus * (step - target + 1)
    return scores


def length_report(n_tokens: list[int], texts: list[str], target: int) -> dict:
    """Length metrics for texts generated with one target.

    Args:
        n_tokens: Length of each continuation, in GPT-2 tokens.
        texts: The continuations.
        target: The target length.

    Returns:
        Mean absolute error in tokens, share within ±5 tokens, and share that
        end with a complete sentence.
    """
    errors = [abs(n - target) for n in n_tokens]
    complete = [ends_sentence(t) for t in texts]
    return {"mean_abs_error": sum(errors) / len(errors),
            "within_5": sum(e <= 5 for e in errors) / len(errors),
            "complete_sentence": sum(complete) / len(complete)}


def ends_sentence(text: str) -> bool:
    """True if ``text`` ends with ".", "!" or "?" (optionally then a quote or bracket)."""
    text = text.rstrip().rstrip("".join(_CLOSERS))
    return text.endswith(_END_CHARS)
