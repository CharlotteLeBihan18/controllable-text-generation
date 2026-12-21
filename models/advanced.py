"""Controlled generation with FUDGE (PPLM is in ``models/pplm.py``).

* **FUDGE** (Yang & Klein, 2021): at every decoding step, take GPT-2's top-k
  candidate next tokens, ask a small classifier "if I add this token, how
  likely is the finished text to be positive?", and multiply GPT-2's
  probability by that score. GPT-2 itself is never changed.

* **PPLM** (Dathathri et al., 2020): at every step, use the gradient of an
  attribute classifier to nudge GPT-2's hidden states (its key/value cache)
  towards the target attribute, then generate from the nudged states.
  See ``models/pplm.py``.

The FUDGE rule, written with probabilities. For a candidate token x, given
the text so far x_<t:

    P(x | x_<t, positive)  ∝  P_GPT2(x | x_<t)  *  P_judge(positive | x_<t, x)^λ

* P_GPT2 keeps the text fluent (GPT-2 still decides what is likely English).
* P_judge pushes towards tokens that lead to a positive text.
* λ ("strength") sets the balance. λ = 0 is plain GPT-2 with top-k sampling;
  λ = 1 is the formula from the paper; larger λ steers harder.

We work with logarithms so the product becomes a sum, which is numerically
safer:  score(x) = log P_GPT2(x) + λ * log P_judge(positive).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.length import adjust_for_length, sentence_end_ids, stop_ids
from models.utils import cache_kwargs, set_seed

if TYPE_CHECKING:   # only for type hints
    from models.baseline import GPT2Generator


class FudgeClassifier(nn.Module):
    """The FUDGE judge: reads a text token by token and, after each token,
    guesses how likely the FINISHED text is to be positive.

    It is deliberately small (about 6.8M parameters, against 124M for GPT-2):
    it is called on 50 candidates at every generation step, so it must be fast.
    """

    def __init__(self, vocab_size: int, emb_dim: int = 128, hidden_dim: int = 256) -> None:
        """Create the three layers.

        Args:
            vocab_size: Number of tokens in GPT-2's vocabulary (``len(tokenizer)``).
            emb_dim: Size of the vector that represents each token.
            hidden_dim: Size of the LSTM's "memory" of the text read so far.
        """
        super().__init__()
        # Turns each token id (a number from 0 to 50256) into a learned vector.
        self.emb = nn.Embedding(vocab_size, emb_dim)
        # Reads the vectors from left to right and keeps a running memory.
        # batch_first=True means tensors are shaped (batch, seq_len, ...).
        self.lstm = nn.LSTM(emb_dim, hidden_dim, batch_first=True)
        # Turns each memory vector into one number: the "positive" logit.
        self.out = nn.Linear(hidden_dim, 1)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Score every prefix of every text in the batch.

        Args:
            input_ids: Token ids, shape (batch, seq_len).

        Returns:
            Logits of shape (batch, seq_len). ``logits[b, t]`` is the judge's
            guess for the prefix ``input_ids[b, :t+1]``: the LSTM output at
            position t has only seen tokens 0..t. Apply ``torch.sigmoid`` to
            get a probability; logit > 0 means "more likely positive".
        """
        x = self.emb(input_ids)          # (batch, seq_len, emb_dim)
        outputs, _ = self.lstm(x)        # (batch, seq_len, hidden_dim)
        return self.out(outputs).squeeze(-1)  # (batch, seq_len)


@torch.no_grad()
def fudge_generate(generator: GPT2Generator, judge: FudgeClassifier, prompt: str, seed: int,
                   max_new_tokens: int = 40, top_k: int = 50,
                   strength: float = 1.0, temperature: float = 1.0,
                   extra_judges: list[tuple[FudgeClassifier, float]] = (),
                   gpt2_prefix: str = "", target_length: int | None = None,
                   length_slack: int = 20, end_bonus: float = 1.0) -> str:
    """Continue ``prompt`` with GPT-2, steered by one or more judges.

    At every step:
      1. GPT-2 gives a probability to every possible next token.
      2. Keep only the ``top_k`` most likely candidates.
      3. Each judge scores "text so far + candidate" for each of them.
      4. Combine: log P_GPT2 + Σ strength_j * log P_judge_j(attribute).
      5. Turn the combined scores back into probabilities and sample one token.

    Several judges = several controls at once (e.g. positive AND about food):
    because we add log-probabilities, a candidate must please every judge to
    get a high score. This is the product of the probabilities, as if the
    attributes were independent.

    Args:
        generator: A ``GPT2Generator`` (from ``models/baseline.py``).
        judge: A trained ``FudgeClassifier`` (e.g. sentiment), on GPT-2's device.
        prompt: The text to continue, e.g. "The restaurant was".
        seed: Random seed, so the same call always returns the same text.
        max_new_tokens: Length of the continuation, in tokens.
        top_k: Number of GPT-2 candidates the judges re-score at each step.
        strength: λ for ``judge``. 0 switches it off.
        temperature: Divides GPT-2's logits; 1.0 leaves them unchanged.
        extra_judges: More ``(judge, strength)`` pairs, e.g. a topic judge.
        gpt2_prefix: Text that only GPT-2 sees, in front of the prompt (e.g.
            "Positive review: "), to combine FUDGE with the prompt-prefix
            baseline. The judges never see it: they judge the text a reader
            would see.
        target_length: Length control, in tokens (see ``models/length.py``).
            None keeps the fixed length ``max_new_tokens``. Otherwise the
            text cannot end before ``target_length`` tokens, sentence ends
            get a growing bonus after it, and generation stops at the first
            sentence end, or at ``target_length + length_slack`` tokens.
        length_slack: How far past ``target_length`` the text may run.
        end_bonus: How fast the sentence-end bonus grows, per extra token.

    Returns:
        The continuation only, without the prompt (like the baselines).
    """
    set_seed(seed)
    tokenizer, model, device = generator.tokenizer, generator.model, generator.device
    judges = [(judge, strength), *extra_judges]
    for j, _ in judges:
        j.eval()

    # What the judges read: prompt + generated tokens.
    ids = tokenizer(prompt, return_tensors="pt")["input_ids"].to(device)  # (1, prompt_len)
    prompt_len = ids.shape[1]
    # What GPT-2 reads first: prefix + prompt (just the prompt if no prefix).
    next_input = tokenizer(gpt2_prefix + prompt, return_tensors="pt")["input_ids"].to(device)
    past = None        # GPT-2's cache of the text already read (saves recomputing it)
    if target_length is not None:
        max_new_tokens = target_length + length_slack
        enders = sentence_end_ids(tokenizer).to(device)
        stoppers = stop_ids(tokenizer).to(device)
        ender_set = set(enders.tolist())

    for step in range(max_new_tokens):
        # 1. GPT-2's opinion on the next token.
        out = model(input_ids=next_input, use_cache=True, **cache_kwargs(model, past))
        past = out.past_key_values
        log_probs = F.log_softmax(out.logits[0, -1] / temperature, dim=-1)  # (vocab,)
        if target_length is not None:
            log_probs = adjust_for_length(log_probs, step, target_length,
                                          enders, stoppers, end_bonus)

        # 2. Keep the top-k candidates.
        top_log_probs, top_ids = log_probs.topk(top_k)                       # (k,), (k,)

        # 3. Ask each judge about each "text so far + candidate".
        #    candidates has shape (k, current_len + 1): k copies of the text,
        #    each with a different candidate token added at the end.
        candidates = torch.cat([ids.repeat(top_k, 1), top_ids.unsqueeze(1)], dim=1)
        scores = top_log_probs.clone()
        for j, lam in judges:
            if lam == 0:
                continue
            judge_logits = j(candidates)[:, -1]            # guess after the last token
            # 4. Add λ * log P_judge(attribute) to GPT-2's log-probability.
            scores += lam * F.logsigmoid(judge_logits)

        # 5. Sample one of the k candidates in proportion to exp(scores).
        choice = torch.multinomial(F.softmax(scores, dim=-1), num_samples=1)
        next_token = top_ids[choice]                     # shape (1,)

        if next_token.item() == tokenizer.eos_token_id:  # GPT-2 decided the text is over
            break
        ids = torch.cat([ids, next_token.view(1, 1)], dim=1)
        next_input = next_token.view(1, 1)               # GPT-2 only needs the new token
        if (target_length is not None and step + 1 >= target_length
                and next_token.item() in ender_set):         # long enough and the sentence is over
            break

    return tokenizer.decode(ids[0, prompt_len:], skip_special_tokens=True)


def load_judge(path: str, vocab_size: int, device: str = "cpu", **sizes) -> FudgeClassifier:
    """Load judge weights saved by ``src/training.py``.

    Args:
        path: The ``.pt`` file.
        vocab_size: ``len(tokenizer)``, must match training.
        device: "cuda" or "cpu".
        **sizes: ``emb_dim`` / ``hidden_dim`` if they differ from the defaults.

    Returns:
        The judge in evaluation mode, on ``device``.
    """
    judge = FudgeClassifier(vocab_size, **sizes)
    judge.load_state_dict(torch.load(path, map_location=device))
    return judge.to(device).eval()
