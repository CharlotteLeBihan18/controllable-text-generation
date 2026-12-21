"""Unit tests. Run them with:  pytest -q

The fast tests need no GPU and no download. The GPT-2 test downloads the
model, so it is skipped automatically when PyTorch/transformers are missing.
"""

import random

import pytest

from models.utils import load_config, set_seed
from src.evaluation import control_accuracy, distinct_n


# ---------- configuration ----------

def test_config_has_required_keys():
    config = load_config("configs/config.yaml")
    for key in ["seeds", "model", "generation", "prompts", "prompt_prefix",
                "target_sentiment", "evaluation"]:
        assert key in config


# ---------- reproducibility ----------

def test_set_seed_is_reproducible():
    set_seed(42)
    first = [random.random() for _ in range(3)]
    set_seed(42)
    second = [random.random() for _ in range(3)]
    assert first == second


# ---------- evaluation metrics ----------

def test_control_accuracy():
    labels = ["POSITIVE", "NEGATIVE", "POSITIVE", "POSITIVE"]
    assert control_accuracy(labels, "POSITIVE") == 0.75
    assert control_accuracy([], "POSITIVE") == 0.0


def test_distinct_n_all_unique():
    assert distinct_n(["the food was great"], n=1) == 1.0


def test_distinct_n_detects_repetition():
    # "good good good good" has 3 bigrams, all equal to ("good", "good").
    assert distinct_n(["good good good good"], n=2) == pytest.approx(1 / 3)


def test_distinct_n_empty():
    assert distinct_n([], n=2) == 0.0


# ---------- model (slow: downloads GPT-2) ----------

def test_gpt2_generation_is_reproducible():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from models.baseline import GPT2Generator

    generator = GPT2Generator("gpt2", device="cpu")
    kwargs = {"max_new_tokens": 10, "do_sample": True, "top_k": 50}
    a = generator.generate("The restaurant was", seed=0, gen_kwargs=kwargs)
    b = generator.generate("The restaurant was", seed=0, gen_kwargs=kwargs)
    assert a == b          # same seed -> same text
    assert len(a) > 0      # something was generated


# ---------- to do (week 2) ----------

@pytest.mark.skip(reason="FUDGE not implemented yet")
def test_fudge_increases_positive_rate():
    ...
