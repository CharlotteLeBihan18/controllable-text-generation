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


# ---------- FUDGE (week 2) ----------

def test_fudge_classifier_gives_one_score_per_prefix():
    torch = pytest.importorskip("torch")
    from models.advanced import FudgeClassifier

    judge = FudgeClassifier(vocab_size=100)
    logits = judge(torch.randint(0, 100, (2, 7)))
    assert logits.shape == (2, 7)   # 2 texts, 7 prefixes each


def test_fudge_classifier_only_looks_left():
    # The score for a prefix must not change when later tokens change,
    # otherwise the judge would "see the future" during training.
    torch = pytest.importorskip("torch")
    from models.advanced import FudgeClassifier

    judge = FudgeClassifier(vocab_size=100)
    a = torch.tensor([[1, 2, 3, 4]])
    b = torch.tensor([[1, 2, 9, 9]])
    assert torch.allclose(judge(a)[0, :2], judge(b)[0, :2])


def test_masked_loss_ignores_padding():
    torch = pytest.importorskip("torch")
    from src.training import masked_bce_loss

    labels = torch.tensor([1.0])
    mask = torch.tensor([[1, 1, 0]])
    good = torch.tensor([[5.0, 5.0, 0.0]])
    bad_padding = torch.tensor([[5.0, 5.0, -100.0]])   # garbage on the padding token
    assert masked_bce_loss(good, labels, mask) == masked_bce_loss(bad_padding, labels, mask)


def test_fudge_steers_towards_tokens_the_judge_likes():
    # A tiny random GPT-2 (no download) and a fake judge that only likes token 42.
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from models.advanced import fudge_generate

    class FakeTokenizer:
        eos_token_id = 0

        def __call__(self, text, return_tensors=None):
            return {"input_ids": torch.tensor([[5, 6, 7]])}

        def decode(self, ids, skip_special_tokens=True):
            return " ".join(str(i) for i in ids.tolist())

    class FakeGenerator:
        tokenizer = FakeTokenizer()
        device = "cpu"
        model = transformers.GPT2LMHeadModel(transformers.GPT2Config(
            vocab_size=100, n_layer=1, n_embd=16, n_head=2, bos_token_id=0,
            eos_token_id=0)).eval()

    class LovesToken42(torch.nn.Module):
        def forward(self, ids):
            return (ids == 42).float() * 20 - 10   # +10 for token 42, -10 otherwise

    torch.manual_seed(0)
    gen = FakeGenerator()
    # top_k=100 = whole vocabulary, so token 42 is always a candidate.
    off = fudge_generate(gen, LovesToken42(), "x", seed=0, max_new_tokens=10,
                         top_k=100, strength=0).split()
    on = fudge_generate(gen, LovesToken42(), "x", seed=0, max_new_tokens=10,
                        top_k=100, strength=5).split()
    assert on.count("42") > off.count("42")
    assert on.count("42") >= 8
