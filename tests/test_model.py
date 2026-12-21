"""Unit tests. Run them with:  pytest -q

The fast tests need no GPU and no download. The GPT-2 test downloads the
model, so it is skipped automatically when PyTorch/transformers are missing.
"""

import random

import pytest

from models.utils import load_config, set_seed
from src.evaluation import control_accuracy, distinct_n, topic_rate
from src.preprocessing import mentions_food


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


# ---------- FUDGE ----------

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


def make_fake_generator():
    """A tiny random GPT-2 (no download) with a fake tokenizer.

    The tokenizer turns any text into tokens [5, 6, 7] and prints ids as
    numbers, so we can check which tokens were generated.
    """
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")

    class FakeTokenizer:
        eos_token_id = 0

        def __call__(self, text, return_tensors=None):
            return {"input_ids": torch.tensor([[5, 6, 7]])}

        def decode(self, ids, skip_special_tokens=True):
            return " ".join(str(i) for i in ids.tolist())

    class FakeGenerator:
        tokenizer = FakeTokenizer()
        device = "cpu"

    torch.manual_seed(0)
    gen = FakeGenerator()
    gen.model = transformers.GPT2LMHeadModel(transformers.GPT2Config(
        vocab_size=100, n_layer=1, n_embd=16, n_head=2, bos_token_id=0,
        eos_token_id=0)).eval()
    return gen


def loves_token(token_id):
    """A fake FUDGE judge: +10 for ``token_id``, -10 for anything else."""
    import torch

    class Judge(torch.nn.Module):
        def forward(self, ids):
            return (ids == token_id).float() * 20 - 10

    return Judge()


def test_fudge_steers_towards_tokens_the_judge_likes():
    from models.advanced import fudge_generate

    gen = make_fake_generator()
    LovesToken42 = lambda: loves_token(42)   # noqa: E731
    # top_k=100 = whole vocabulary, so token 42 is always a candidate.
    off = fudge_generate(gen, LovesToken42(), "x", seed=0, max_new_tokens=10,
                         top_k=100, strength=0).split()
    on = fudge_generate(gen, LovesToken42(), "x", seed=0, max_new_tokens=10,
                        top_k=100, strength=5).split()
    assert on.count("42") > off.count("42")
    assert on.count("42") >= 8


def test_fudge_combines_several_judges():
    # A judge that likes 42 plus a much stronger judge that likes 43: 43 wins.
    from models.advanced import fudge_generate

    gen = make_fake_generator()
    out = fudge_generate(gen, loves_token(42), "x", seed=0, max_new_tokens=10,
                         top_k=100, strength=1,
                         extra_judges=[(loves_token(43), 5)]).split()
    assert out.count("43") > out.count("42")


def test_fudge_prefix_is_not_in_the_output():
    from models.advanced import fudge_generate

    gen = make_fake_generator()
    out = fudge_generate(gen, loves_token(42), "x", seed=0, max_new_tokens=5,
                         top_k=100, strength=0, gpt2_prefix="Positive review: ")
    assert len(out.split()) == 5     # only the 5 new tokens, no prompt or prefix


# ---------- PPLM ----------

def test_pplm_runs_and_is_reproducible():
    from models.pplm import PPLMDiscriminator, pplm_generate

    gen = make_fake_generator()
    disc = PPLMDiscriminator(hidden_size=16)
    a = pplm_generate(gen, "x", seed=0, discriminator=disc, bow_ids=[42],
                      max_new_tokens=5, top_k=100, num_iterations=2)
    b = pplm_generate(gen, "x", seed=0, discriminator=disc, bow_ids=[42],
                      max_new_tokens=5, top_k=100, num_iterations=2)
    assert a == b and len(a.split()) == 5


def test_pplm_with_zero_stepsize_changes_nothing():
    # stepsize 0 = no nudge, so the text must equal GPT-2 with no attribute model.
    from models.pplm import PPLMDiscriminator, pplm_generate

    gen = make_fake_generator()
    nudged = pplm_generate(gen, "x", seed=0, discriminator=PPLMDiscriminator(16),
                           stepsize=0.0, max_new_tokens=8, top_k=100)
    plain = pplm_generate(gen, "x", seed=0, max_new_tokens=8, top_k=100)
    assert nudged == plain


def test_pplm_leaves_gpt2_unchanged():
    import torch
    from models.pplm import PPLMDiscriminator, pplm_generate

    gen = make_fake_generator()
    before = [p.clone() for p in gen.model.parameters()]
    hooks = lambda: [len(layer.attn.c_attn._forward_hooks)  # noqa: E731
                     for layer in gen.model.transformer.h]
    hooks_before = hooks()
    pplm_generate(gen, "x", seed=0, discriminator=PPLMDiscriminator(16),
                  max_new_tokens=3, top_k=100, stepsize=0.5)
    assert all(torch.equal(a, b) for a, b in zip(before, gen.model.parameters()))
    assert hooks() == hooks_before      # our hooks were removed


# ---------- topic control ----------

def test_mentions_food():
    assert mentions_food("Great pizza and friendly staff")
    assert not mentions_food("The staff were friendly")
    assert not mentions_food("They had a supermenu")    # whole words only


def test_topic_rate():
    assert topic_rate(["the pizza", "the staff", "my lunch", "nice"]) == 0.5
    assert topic_rate([]) == 0.0


# ---------- statistics and error analysis ----------

def test_bootstrap_ci_contains_the_mean():
    from src.significance import bootstrap_ci

    est, low, high = bootstrap_ci([1, 0, 1, 1, 0, 1, 1, 1, 0, 1], n_boot=2000)
    assert est == 0.7 and low <= 0.7 <= high and 0 <= low < high <= 1


def test_permutation_test_spots_a_real_difference_and_not_a_fake_one():
    from src.significance import paired_permutation_test

    always, never = [1] * 40, [0] * 40
    assert paired_permutation_test(always, never, n_perm=2000) < 0.01
    assert paired_permutation_test(always, always, n_perm=2000) == 1.0


def test_error_types():
    import pandas as pd
    from src.error_analysis import classify_error

    def row(text, label="NEGATIVE", conf=0.95, ppl=20.0):
        return pd.Series({"text": text, "label": label, "confidence": conf, "perplexity": ppl})

    assert classify_error(row("great pizza here", "POSITIVE"), needs_food=True) is None
    assert classify_error(row("soup soup soup soup soup soup soup"), False) == "repetition"
    assert classify_error(row("bad."), False) == "too_short"
    assert classify_error(row("words that do not go together at all", ppl=500), False) == "incoherent"
    assert classify_error(row("the staff were lovely and kind", "POSITIVE"), True) == "positive_but_no_food"
    assert classify_error(row("the staff were rude and slow today"), False) == "clearly_negative"
    assert classify_error(row("the staff were there on a tuesday", conf=0.6), False) == "neutral_or_mixed"


# ---------- demo (app.py helpers) ----------

def test_validate_prompt_rejects_bad_inputs():
    pytest.importorskip("torch")
    from src.demo_backend import MAX_PROMPT_CHARS, validate_prompt

    assert validate_prompt("The restaurant was") is None
    assert validate_prompt("") is not None
    assert validate_prompt("   \n ") is not None
    assert validate_prompt("x" * (MAX_PROMPT_CHARS + 1)) is not None
    assert validate_prompt("bad\x00text") is not None


def test_build_prefix_matches_the_config():
    pytest.importorskip("torch")
    from src.demo_backend import build_prefix

    config = load_config("configs/config.yaml")
    assert build_prefix("Positive", food=False) == config["prompt_prefix"]
    assert build_prefix("Positive", food=True) == config["topic"]["prompt_prefix"]
    assert build_prefix("No control", food=False) == ""


def test_negated_judge_flips_the_probability():
    torch = pytest.importorskip("torch")
    from models.advanced import FudgeClassifier
    from src.demo_backend import NegatedJudge

    judge = FudgeClassifier(vocab_size=50)
    ids = torch.randint(0, 50, (1, 6))
    p_pos = torch.sigmoid(judge(ids))
    p_neg = torch.sigmoid(NegatedJudge(judge)(ids))
    assert torch.allclose(p_pos + p_neg, torch.ones_like(p_pos))


def test_weights_are_found_locally_or_reported_missing(tmp_path):
    pytest.importorskip("torch")
    from src.demo_backend import find_or_download

    local = tmp_path / "judge.pt"
    local.write_bytes(b"weights")
    assert find_or_download(local, None)[0] == local

    path, message = find_or_download(tmp_path / "missing.pt", None)
    assert path is None and "not found" in message


def test_weights_are_downloaded_when_missing(tmp_path):
    pytest.importorskip("torch")
    from src.demo_backend import find_or_download

    # A "server" folder reached through a file:// URL, so no network is needed.
    server = tmp_path / "server"
    server.mkdir()
    (server / "judge.pt").write_bytes(b"weights")
    target = tmp_path / "checkpoints" / "judge.pt"
    path, message = find_or_download(target, server.as_uri() + "/")
    assert path == target and target.read_bytes() == b"weights"
    assert "downloaded" in message

    # A failed download leaves no half-written file behind.
    path, _ = find_or_download(tmp_path / "checkpoints" / "other.pt", server.as_uri())
    assert path is None and not (tmp_path / "checkpoints" / "other.pt.part").exists()


def test_judge_trajectory_has_one_score_per_token():
    torch = pytest.importorskip("torch")
    from models.advanced import FudgeClassifier
    from src.demo_backend import judge_trajectory

    class Tok:
        def encode(self, text):
            return [ord(c) % 50 for c in text]

        def decode(self, ids):
            return "?"

    tokens, probs = judge_trajectory(FudgeClassifier(vocab_size=50), Tok(), "hello")
    assert len(tokens) == len(probs) == 5
    assert all(0 <= p <= 1 for p in probs)


# ---- Length control ----

def make_length_generator():
    """The fake generator, with a tokenizer whose token 9 is "." and 3 is a line break."""
    gen = make_fake_generator()
    base = type(gen.tokenizer)

    class Tokenizer(base):
        def __len__(self):
            return 100

        def decode(self, ids, skip_special_tokens=True):
            ids = ids.tolist() if hasattr(ids, "tolist") else list(ids)
            names = {9: ".", 3: "\n"}
            return " ".join(names.get(i, f"w{i}") for i in ids)

    gen.tokenizer = Tokenizer()
    return gen


def test_length_rule_bans_early_end_and_boosts_sentence_ends():
    import torch
    from models.length import adjust_for_length

    log_probs = torch.zeros(10)
    enders, stoppers = torch.tensor([9]), torch.tensor([0, 3])
    early = adjust_for_length(log_probs, step=2, target=5, enders=enders, stoppers=stoppers)
    assert early[0] == float("-inf") and early[3] == float("-inf") and early[9] == 0
    late = adjust_for_length(log_probs, step=7, target=5, enders=enders, stoppers=stoppers)
    assert late[9] == 3 and late[0] == 0


def test_length_control_reaches_target_and_ends_on_a_sentence_end():
    from models.advanced import fudge_generate

    gen = make_length_generator()
    for seed in range(3):
        out = fudge_generate(gen, loves_token(42), "x", seed=seed, top_k=100,
                             strength=0, target_length=8, length_slack=30,
                             end_bonus=3.0).split()
        assert len(out) >= 8
        assert out[-1] == "." or len(out) == 38


def test_ends_sentence():
    from models.length import ends_sentence

    assert ends_sentence("It was great.") and ends_sentence('He said "yes!"')
    assert not ends_sentence("It was great and")


# ---- CommonGen ----

def test_commongen_coverage_and_word_forms():
    from src.commongen import coverage, word_forms

    assert {"dogs", "running", "stopped", "danced"} <= (
        word_forms("dog") | word_forms("run") | word_forms("stop") | word_forms("dance"))
    assert coverage("The dogs are running.", ["dog", "run", "ball"]) == pytest.approx(2 / 3)


def test_commongen_bleu_and_rouge_are_perfect_on_a_reference():
    pytest.importorskip("nltk")
    pytest.importorskip("rouge_score")
    from src.commongen import bleu4, rouge_l

    refs = [["The dog catches the frisbee in the park today."]]
    assert bleu4(["The dog catches the frisbee in the park today."], refs) == pytest.approx(1.0)
    assert rouge_l(["The dog catches the frisbee in the park today."], refs) == pytest.approx(1.0)


# ---- Human evaluation ----

def test_human_eval_sheet_is_blind_and_analysis_runs():
    import pandas as pd
    from src.human_eval import METHODS, analyze, make_sheet

    rows = [{"method": m, "prompt": f"p{i}", "seed": 0, "text": f"{m} {i}",
             "label": "POSITIVE" if i % 2 else "NEGATIVE", "perplexity": 10 + i}
            for m in METHODS for i in range(12)]
    sheet, key = make_sheet(pd.DataFrame(rows), n_pairs=10)
    assert len(sheet) == 50 and "method" not in sheet.columns
    assert sorted(key["method"].value_counts().tolist()) == [10] * 5
    sheet["fluency"], sheet["review"] = 3, 1
    sheet["positive"] = (key.set_index("id").loc[sheet["id"], "label"] == "POSITIVE").astype(int).values
    result = analyze(sheet, key)
    assert result["judge_accuracy"] == 1.0 and result["judge_kappa"] == pytest.approx(1.0)
