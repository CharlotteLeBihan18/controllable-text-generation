"""PPLM: Plug and Play Language Models (Dathathri et al., 2020).

FUDGE changes *which token we pick*. PPLM changes *what GPT-2 is thinking*.

GPT-2 remembers the text it has read as "keys" and "values" in every layer
(its past, or cache). At every generation step PPLM:

  1. Runs GPT-2 normally and gets the next-token probabilities p_unpert.
  2. Adds a small change Δ to the keys and values of the past, and asks an
     attribute model "how positive would the text be with this Δ?".
  3. Takes the gradient of that answer with respect to Δ and moves Δ a small
     step in the direction that makes the text more positive. Repeat a few
     times (``num_iterations``).
  4. Runs GPT-2 with the nudged past and gets p_pert.
  5. Mixes p_pert with p_unpert so the text stays fluent, and samples.

GPT-2's weights never change: only its memory of the current text is nudged.

Two attribute models are supported, and can be combined:

* **Discriminator** (sentiment): a single linear layer that reads the average
  of GPT-2's last hidden states. Trained on Yelp (``src/training.py``).
* **Bag of words** (topic): loss = -log Σ_{w in bag} P(next token = w), so the
  gradient pushes towards words such as "pizza" or "menu".

Two safeguards keep the text fluent:

* a **KL penalty** (``kl_scale``) stops p_pert drifting too far from p_unpert;
* **geometric mixing** (``gm_scale``): p ∝ p_pert^gm * p_unpert^(1-gm).

Implementation note: the original code edits GPT-2's key/value cache
directly. The cache format changes between versions of the transformers
library, so instead we re-run the whole (short) text at every step and add Δ
to the keys and values through a *forward hook* on each attention layer's
``c_attn`` projection, the layer that produces queries, keys and values.
It is slower, but it works the same way and does not depend on the cache.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

if TYPE_CHECKING:   # only for type hints
    from transformers import PreTrainedModel, PreTrainedTokenizerBase

    from models.baseline import GPT2Generator

from models.utils import set_seed


class PPLMDiscriminator(nn.Module):
    """Sentiment attribute model for PPLM: one linear layer on top of GPT-2.

    Input: the average of GPT-2's last-layer hidden states over the text
    (a vector of 768 numbers for GPT-2 small). Output: one "positive" logit.
    It must read GPT-2's *hidden states* (not tokens) so that gradients can
    flow back from its answer into GPT-2's keys and values.
    """

    def __init__(self, hidden_size: int = 768) -> None:
        """One linear layer from GPT-2's hidden size to a single logit."""
        super().__init__()
        self.linear = nn.Linear(hidden_size, 1)

    def forward(self, mean_hidden: torch.Tensor) -> torch.Tensor:
        """``mean_hidden``: (batch, hidden_size) -> logits (batch,)."""
        return self.linear(mean_hidden).squeeze(-1)


@torch.no_grad()
def mean_hidden_states(model: PreTrainedModel, input_ids: torch.Tensor,
                       attention_mask: torch.Tensor) -> torch.Tensor:
    """Average of GPT-2's last hidden states over the real tokens.

    Used to build the discriminator's training data.

    Args:
        model: GPT-2 (``AutoModelForCausalLM``).
        input_ids: (batch, seq_len) token ids.
        attention_mask: (batch, seq_len), 1 for real tokens, 0 for padding.

    Returns:
        (batch, hidden_size) tensor.
    """
    out = model(input_ids=input_ids, attention_mask=attention_mask,
                output_hidden_states=True)
    hidden = out.hidden_states[-1]                      # (batch, seq_len, hidden)
    mask = attention_mask.unsqueeze(-1).float()
    return (hidden * mask).sum(dim=1) / mask.sum(dim=1)


def bow_token_ids(tokenizer: PreTrainedTokenizerBase, words: list[str]) -> list[int]:
    """GPT-2 token ids for a bag of words.

    Only words that are a single GPT-2 token are kept (with and without a
    leading space, since " pizza" and "pizza" are different tokens).
    """
    ids = set()
    for word in words:
        for variant in (" " + word, " " + word.capitalize()):
            toks = tokenizer.encode(variant)
            if len(toks) == 1:
                ids.add(toks[0])
    return sorted(ids)


def pplm_generate(generator: GPT2Generator, prompt: str, seed: int,
                  discriminator: PPLMDiscriminator | None = None,
                  bow_ids: list[int] | None = None,
                  max_new_tokens: int = 40, top_k: int = 50,
                  stepsize: float = 0.04, num_iterations: int = 5,
                  gamma: float = 1.0, kl_scale: float = 0.01,
                  gm_scale: float = 0.95, target: float = 1.0) -> str:
    """Continue ``prompt`` with PPLM.

    Args:
        generator: A ``GPT2Generator``.
        prompt: The text to continue.
        seed: Random seed.
        discriminator: Sentiment attribute model, or None.
        bow_ids: Token ids of a topic bag of words, or None.
        max_new_tokens: Length of the continuation.
        top_k: Sample among the k most likely tokens of the final mixture.
        stepsize: Size of each gradient step on Δ: the main "strength" knob.
        num_iterations: Gradient steps per generated token.
        gamma: Gradient normalisation exponent (1.0 = unit-length steps).
        kl_scale: Weight of the KL penalty that keeps p_pert close to p_unpert.
        gm_scale: Weight of p_pert in the final mixture (1 = only p_pert).
        target: 1.0 = steer towards positive, 0.0 = towards negative.

    Returns:
        The continuation only, without the prompt.
    """
    set_seed(seed)
    tokenizer, model, device = generator.tokenizer, generator.model, generator.device
    model.eval()
    for p in model.parameters():          # GPT-2 is frozen: only Δ gets gradients
        p.requires_grad_(False)
    layers = model.transformer.h
    hidden_size = model.config.n_embd
    wte = model.transformer.wte.weight     # token embedding table (vocab, hidden)

    ids = tokenizer(prompt, return_tensors="pt")["input_ids"].to(device)
    prompt_len = ids.shape[1]

    # Δ for each layer, shaped (1, n_past, 2*hidden): one change for the key
    # and value of every past position. It accumulates over steps, as in the
    # original PPLM where the nudged past is kept.
    deltas = [torch.zeros(1, 0, 2 * hidden_size, device=device) for _ in layers]

    # The hooks add `active[i]` to the key/value part of layer i's c_attn
    # output, on the first n_past positions only.
    active: list[torch.Tensor | None] = [None] * len(layers)

    def make_hook(i: int) -> Callable:
        """Forward hook for layer i: adds that layer's change to its past keys/values."""
        def hook(module: nn.Module, inputs: tuple,
                 output: torch.Tensor) -> torch.Tensor:
            """Return ``output`` with the change added on the past positions."""
            d = active[i]
            if d is None or d.shape[1] == 0:
                return output
            pad_q = torch.zeros(1, d.shape[1], hidden_size, device=output.device)
            change = torch.cat([pad_q, d], dim=-1)              # leave the queries alone
            rest = torch.zeros(1, output.shape[1] - d.shape[1], 3 * hidden_size,
                               device=output.device)
            return output + torch.cat([change, rest], dim=1)    # only the past positions
        return hook

    handles = [layer.attn.c_attn.register_forward_hook(make_hook(i))
               for i, layer in enumerate(layers)]
    try:
        for _ in range(max_new_tokens):
            n_past = ids.shape[1] - 1     # every position before the last token
            # The token that was "current" last step is now part of the past.
            deltas = [torch.cat([d, torch.zeros(1, n_past - d.shape[1], 2 * hidden_size,
                                                device=device)], dim=1) for d in deltas]

            # 1. Unperturbed next-token probabilities.
            active[:] = [None] * len(layers)
            with torch.no_grad():
                p_unpert = F.softmax(model(ids).logits[0, -1], dim=-1)

            # 2-3. Nudge Δ with a few gradient steps.
            if n_past > 0 and (discriminator is not None or bow_ids):
                for _ in range(num_iterations):
                    step = [torch.zeros_like(d, requires_grad=True) for d in deltas]
                    active[:] = [d + s for d, s in zip(deltas, step)]
                    embeds = model.transformer.wte(ids)                     # (1, L, hidden)
                    out = model(inputs_embeds=embeds, output_hidden_states=True)
                    probs = F.softmax(out.logits[0, -1], dim=-1)
                    loss = torch.zeros((), device=device)
                    if discriminator is not None:
                        # Add the *expected* next token (probability-weighted
                        # embedding) so the classifier sees where the text is going.
                        future = (probs @ wte).view(1, 1, -1)
                        out2 = model(inputs_embeds=torch.cat([embeds, future], dim=1),
                                     output_hidden_states=True)
                        mean_hidden = out2.hidden_states[-1].mean(dim=1)   # (1, hidden)
                        logit = discriminator(mean_hidden)
                        loss = loss + F.binary_cross_entropy_with_logits(
                            logit, torch.full_like(logit, target))
                    if bow_ids:
                        loss = loss - torch.log(probs[bow_ids].sum() + 1e-12)
                    if kl_scale > 0:
                        kl = (probs * (torch.log(probs + 1e-12)
                                       - torch.log(p_unpert + 1e-12))).sum()
                        loss = loss + kl_scale * kl
                    loss.backward()
                    with torch.no_grad():
                        for i, s in enumerate(step):
                            grad = s.grad
                            norm = grad.norm() + 1e-15
                            # Move against the gradient (to lower the loss), with a
                            # step of fixed length `stepsize` per layer.
                            deltas[i] = deltas[i] - stepsize * grad / norm ** gamma

            # 4. Next-token probabilities with the nudged past.
            active[:] = deltas
            with torch.no_grad():
                p_pert = F.softmax(model(ids).logits[0, -1], dim=-1)

            # 5. Geometric mix, keep the top-k and sample.
            with torch.no_grad():
                mixed = p_pert ** gm_scale * p_unpert ** (1 - gm_scale)
                top_p, top_ids = mixed.topk(top_k)
                choice = torch.multinomial(top_p / top_p.sum(), num_samples=1)
                next_token = top_ids[choice]
            if next_token.item() == tokenizer.eos_token_id:
                break
            ids = torch.cat([ids, next_token.view(1, 1)], dim=1)
    finally:
        for h in handles:                 # always remove the hooks from GPT-2
            h.remove()
        for p in model.parameters():
            p.requires_grad_(True)

    return tokenizer.decode(ids[0, prompt_len:], skip_special_tokens=True)


def load_discriminator(path: str, hidden_size: int = 768,
                       device: str = "cpu") -> PPLMDiscriminator:
    """Load discriminator weights saved by ``src/training.py``."""
    disc = PPLMDiscriminator(hidden_size)
    disc.load_state_dict(torch.load(path, map_location=device))
    return disc.to(device).eval()
