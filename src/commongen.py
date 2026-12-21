"""CommonGen: constrained generation with lexical constraints, BLEU and ROUGE.

CommonGen (Lin et al., 2020) gives a set of 3–5 concepts, e.g.
``dog, frisbee, catch, throw``, and asks for one everyday sentence that uses
all of them. The validation split has several human reference sentences per
concept set, so the output can be scored with BLEU-4 and ROUGE-L, and the
constraint itself with *coverage* (share of concepts that appear).

Usage (from the repository root; a GPU makes it faster but is not required):

    python -m src.commongen

Methods, all with the same frozen GPT-2 small and top-k sampling:

* ``zero_shot``: an instruction, then "Sentence:".
* ``few_shot``: three solved examples, then the concept set.
* ``few_shot+boost λ``: few-shot, plus a *keyword boost* at decoding time:
  every token that starts a word form of a concept that is not yet in the
  sentence gets +λ added to its log-probability. It is a rule-based cousin of
  FUDGE (the "judge" is "does this token start a missing concept?") and of
  PPLM's bag of words, but costs nothing.

Outputs ``results/commongen.csv`` (every sentence) and
``results/commongen_summary.md``.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd
import torch
import torch.nn.functional as F

from models.baseline import GPT2Generator
from models.utils import get_device, load_config, set_seed

if TYPE_CHECKING:   # only for type hints
    from transformers import PreTrainedTokenizerBase

RESULTS = Path("results")

FEW_SHOT = [  # hand-written; concept sets that also appear in the evaluation are dropped
    ("apple, tree, pick", "She climbs the tree to pick a ripe apple."),
    ("car, wash, water", "He uses a hose to wash the car with water."),
    ("music, crowd, play", "The band plays loud music for a large crowd."),
]


def load_commongen(n_sets: int) -> pd.DataFrame:
    """First ``n_sets`` concept sets of the validation split, with all references.

    Returns:
        One row per concept set: ``concepts`` (list of str) and
        ``references`` (list of str).
    """
    from datasets import load_dataset

    data = load_dataset("allenai/common_gen", split="validation").to_pandas()
    grouped = (data.groupby("concept_set_idx", sort=True)
                   .agg(concepts=("concepts", "first"), references=("target", list))
                   .reset_index())
    shown = {frozenset(c.split(", ")) for c, _ in FEW_SHOT}
    grouped = grouped[~grouped["concepts"].map(lambda c: frozenset(c) in shown)]
    return grouped.head(n_sets)


def make_prompt(concepts: list[str], few_shot: bool) -> str:
    """The text GPT-2 continues."""
    if not few_shot:
        return ("Write one sentence that uses all of these words: "
                f"{', '.join(concepts)}.\nSentence:")
    shots = "".join(f"Concepts: {c}\nSentence: {s}\n\n" for c, s in FEW_SHOT)
    return f"{shots}Concepts: {', '.join(concepts)}\nSentence:"


def word_forms(concept: str) -> set[str]:
    """Simple inflections of a concept: plural, past, -ing (regular forms only)."""
    w = concept.lower()
    forms = {w, w + "s", w + "es", w + "ed", w + "d", w + "ing", w + "er", w + "ers"}
    if w.endswith("e"):
        forms |= {w[:-1] + "ing", w[:-1] + "er"}
    if w.endswith("y"):
        forms |= {w[:-1] + "ies", w[:-1] + "ied"}
    if re.fullmatch(r".*[^aeiou][aeiou][bdgklmnprt]", w):   # run -> running, stop -> stopped
        forms |= {w + w[-1] + "ing", w + w[-1] + "ed", w + w[-1] + "er"}
    return forms


def words(text: str) -> list[str]:
    """Lower-cased word and punctuation tokens."""
    return re.findall(r"\w+|[^\w\s]", text.lower())


def coverage(sentence: str, concepts: list[str]) -> float:
    """Share of concepts that appear in ``sentence`` in some regular form."""
    present = set(words(sentence or ""))
    return sum(bool(word_forms(c) & present) for c in concepts) / len(concepts)


def concept_token_ids(tokenizer: PreTrainedTokenizerBase,
                      concepts: list[str]) -> dict[str, list[int]]:
    """For each concept, the first GPT-2 token of each of its word forms
    (with and without a leading space, lower case and capitalised)."""
    ids = {}
    for c in concepts:
        firsts = set()
        for form in word_forms(c):
            for variant in (" " + form, form, " " + form.capitalize(), form.capitalize()):
                firsts.add(tokenizer(variant)["input_ids"][0])
        ids[c] = sorted(firsts)
    return ids


@torch.no_grad()
def generate_sentence(generator: GPT2Generator, concepts: list[str], seed: int,
                      few_shot: bool = True, boost: float = 0.0,
                      max_new_tokens: int = 32, top_k: int = 10) -> str:
    """Write one sentence for ``concepts``; stops at the end of the line.

    Args:
        generator: A loaded GPT-2.
        concepts: The concept set.
        seed: Random seed.
        few_shot: Show the three solved examples first.
        boost: λ of the keyword boost; 0 switches it off.
        max_new_tokens: Hard limit on the sentence length.
        top_k: Sample among the k most likely tokens.

    Returns:
        The sentence, stripped.
    """
    set_seed(seed)
    tok, model, device = generator.tokenizer, generator.model, generator.device
    concept_ids = concept_token_ids(tok, concepts)
    ids = tok(make_prompt(concepts, few_shot), return_tensors="pt")["input_ids"].to(device)
    next_input, past, out_ids = ids, None, []
    for _ in range(max_new_tokens):
        out = model(input_ids=next_input, past_key_values=past, use_cache=True)
        past = out.past_key_values
        scores = F.log_softmax(out.logits[0, -1], dim=-1)
        if boost:
            text_so_far = tok.decode(out_ids)
            present = set(words(text_so_far))
            missing = [c for c in concepts if not word_forms(c) & present]
            for c in missing:
                scores[concept_ids[c]] += boost
        top_scores, top_ids = scores.topk(top_k)
        choice = torch.multinomial(F.softmax(top_scores, dim=-1), 1)
        token = top_ids[choice].item()
        if token == tok.eos_token_id or "\n" in tok.decode([token]):
            break
        out_ids.append(token)
        next_input = torch.tensor([[token]], device=device)
    return tok.decode(out_ids).strip()


def bleu4(hypotheses: list[str], references: list[list[str]]) -> float:
    """Corpus BLEU-4 with several references per sentence (NLTK, smoothing 1)."""
    from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu

    return corpus_bleu([[words(r) for r in refs] for refs in references],
                       [words(h) for h in hypotheses],
                       smoothing_function=SmoothingFunction().method1)


def rouge_l(hypotheses: list[str], references: list[list[str]]) -> float:
    """Mean ROUGE-L F1, taking the best reference for each sentence."""
    from rouge_score import rouge_scorer

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    best = [max(scorer.score(r, h)["rougeL"].fmeasure for r in refs) if h else 0.0
            for h, refs in zip(hypotheses, references)]
    return sum(best) / len(best)


def summarize_commongen(df: pd.DataFrame) -> pd.DataFrame:
    """BLEU-4, ROUGE-L, mean coverage and share with every concept, per method."""
    rows = []
    df = df.assign(sentence=df["sentence"].fillna(""))
    for method, g in df.groupby("method", sort=False):
        rows.append({
            "method": method, "n": len(g),
            "BLEU-4": round(100 * bleu4(g["sentence"].tolist(), g["references"].tolist()), 1),
            "ROUGE-L": round(100 * rouge_l(g["sentence"].tolist(), g["references"].tolist()), 1),
            "coverage": round(g["coverage"].mean(), 3),
            "all_concepts": round((g["coverage"] == 1).mean(), 3),
            "mean_words": round(g["sentence"].map(lambda s: len(s.split())).mean(), 1),
            "empty": round((g["sentence"] == "").mean(), 3),
        })
    return pd.DataFrame(rows)


def main() -> None:
    """Run the CommonGen evaluation and save its texts and scores under ``results/``."""
    config = load_config("configs/config.yaml")
    cg = config["commongen"]
    RESULTS.mkdir(exist_ok=True)
    generator = GPT2Generator(config["model"]["name"], get_device())
    sets = load_commongen(cg["n_concept_sets"])
    methods = {"zero_shot": {"few_shot": False}, "few_shot": {"few_shot": True}}
    for lam in cg["boost_strengths"]:
        methods[f"few_shot+boost λ={lam}"] = {"few_shot": True, "boost": lam}
    rows = []
    for name, kwargs in methods.items():
        print(f"Generating: {name}", flush=True)
        for _, item in sets.iterrows():
            concepts = list(item["concepts"])
            sentence = generate_sentence(generator, concepts, cg["seed"],
                                         max_new_tokens=cg["max_new_tokens"],
                                         top_k=cg["top_k"], **kwargs)
            rows.append({"method": name, "concepts": ", ".join(concepts),
                         "sentence": sentence, "references": list(item["references"]),
                         "coverage": coverage(sentence, concepts)})
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "commongen.csv", index=False)
    table = summarize_commongen(df)
    print(table.to_string(index=False))
    (RESULTS / "commongen_summary.md").write_text(table.to_markdown(index=False))


if __name__ == "__main__":
    main()
