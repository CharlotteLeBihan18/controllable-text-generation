"""Baseline text generators (no real control yet).

Two baselines give the reference numbers that FUDGE and PPLM must beat:

1. **Plain GPT-2**: continue the prompt as is. Shows the sentiment GPT-2
   produces "naturally".
2. **Prompt prefix**: put an instruction such as "Positive review: " in front
   of the prompt. The cheapest way to try to steer the model, with no extra
   model and no training.
"""

from __future__ import annotations

from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from models.utils import set_seed


class GPT2Generator:
    """Wraps GPT-2 and its tokenizer so generating text is one function call."""

    def __init__(self, model_name: str = "gpt2", device: str = "cpu") -> None:
        """Download (the first time) and load GPT-2.

        Args:
            model_name: Name of the model on the Hugging Face Hub.
            device: "cuda" for the GPU, "cpu" otherwise.
        """
        self.device = device
        # The tokenizer turns text into token ids (numbers) and back.
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        # GPT-2 has no padding token; reusing the end-of-text token is the usual fix.
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(model_name).to(device)
        self.model.eval()  # inference mode: turns off dropout

    @torch.no_grad()  # no gradients needed for generation: faster, less memory
    def generate(self, prompt: str, seed: int, gen_kwargs: dict[str, Any]) -> str:
        """Continue ``prompt`` and return only the new text.

        Args:
            prompt: The text GPT-2 should continue.
            seed: Random seed, so the same call always returns the same text.
            gen_kwargs: Decoding settings from the config (top_k, top_p, ...).

        Returns:
            The continuation, without the prompt.
        """
        set_seed(seed)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        output_ids = self.model.generate(
            **inputs,
            pad_token_id=self.tokenizer.eos_token_id,
            **gen_kwargs,
        )
        # output_ids holds prompt + continuation; keep only the new tokens.
        new_ids = output_ids[0, inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(new_ids, skip_special_tokens=True)


def generate_plain(generator: GPT2Generator, prompt: str, seed: int,
                   gen_kwargs: dict[str, Any]) -> str:
    """Baseline 1: plain GPT-2, the prompt is used unchanged."""
    return generator.generate(prompt, seed, gen_kwargs)


def generate_with_prefix(generator: GPT2Generator, prompt: str, prefix: str,
                         seed: int, gen_kwargs: dict[str, Any]) -> str:
    """Baseline 2: add ``prefix`` (e.g. "Positive review: ") before the prompt.

    Only the continuation is returned, so it can be judged exactly like
    baseline 1. The prefix itself is never scored.
    """
    return generator.generate(prefix + prompt, seed, gen_kwargs)
