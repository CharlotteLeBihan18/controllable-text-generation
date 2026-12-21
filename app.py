"""Interactive demo: steer GPT-2 towards a sentiment and a topic.

Run it with:

    streamlit run app.py

Type a prompt, pick a method (plain GPT-2, prompt prefix, FUDGE, FUDGE +
prefix or PPLM) and the controls (sentiment, food topic, strength λ), and
the page shows the generated text, the scores of the judges and how long
generation took. Everything runs on CPU with GPT-2 small (124M parameters).

The FUDGE judges and the PPLM discriminator are read from ``checkpoints/``
(where ``src/training.py`` saves them). If a file is missing, the demo
downloads it from ``demo.weights_url`` in ``configs/config.yaml`` (or from the
``CTG_WEIGHTS_URL`` environment variable). Methods whose weights cannot be
found are greyed out with an explanation; plain GPT-2 and the prompt prefix
always work.
"""

from __future__ import annotations

import html
import os
from typing import TYPE_CHECKING, Any

import pandas as pd
import streamlit as st

from models.utils import load_config
from src.demo_backend import (FUDGE_METHODS, MAX_PROMPT_CHARS, METHODS, PPLM_METHOD,
                              Settings, count_parameters, find_or_download,
                              generate, judge_trajectory, size_mb, validate_prompt,
                              weights_url)
from src.preprocessing import _FOOD_RE

if TYPE_CHECKING:   # only for type hints, nothing is imported at run time
    from models.baseline import GPT2Generator
    from src.demo_backend import Result
    from src.evaluation import SentimentJudge

CONFIG_PATH = os.environ.get("CTG_CONFIG", "configs/config.yaml")

st.set_page_config(page_title="Controllable text generation", page_icon="🎛️",
                   layout="wide")


# ---------------------------------------------------------------------------
# Model loading. st.cache_resource keeps each model in memory between clicks,
# so they are loaded once per server, not once per generation.
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading GPT-2 small...")
def load_generator(model_name: str) -> GPT2Generator:
    """GPT-2 small, on CPU."""
    import torch

    from models.baseline import GPT2Generator

    # A few threads is enough for one user and keeps a laptop responsive.
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    return GPT2Generator(model_name, device="cpu")


@st.cache_resource(show_spinner="Loading the FUDGE judges...")
def load_fudge_judge(path: str, url: str | None, vocab_size: int, emb_dim: int,
                     hidden_dim: int) -> tuple[Any, str]:
    """A FUDGE judge, or None, plus a message saying where it came from."""
    from models.advanced import load_judge

    found, message = find_or_download(path, url)
    if found is None:
        return None, message
    try:
        judge = load_judge(str(found), vocab_size, "cpu", emb_dim=emb_dim,
                           hidden_dim=hidden_dim)
    except Exception as err:   # wrong file, or trained with other sizes
        return None, f"`{found}` could not be loaded ({err})"
    return judge, message


@st.cache_resource(show_spinner="Loading the PPLM discriminator...")
def load_pplm_discriminator(path: str, url: str | None,
                            hidden_size: int) -> tuple[Any, str]:
    """The PPLM discriminator, or None, plus a message."""
    from models.pplm import load_discriminator

    found, message = find_or_download(path, url)
    if found is None:
        return None, message
    try:
        disc = load_discriminator(str(found), hidden_size, "cpu")
    except Exception as err:
        return None, f"`{found}` could not be loaded ({err})"
    return disc, message


@st.cache_resource(show_spinner="Loading the DistilBERT sentiment judge...")
def load_sentiment_judge(model_name: str) -> SentimentJudge:
    """The independent judge used in the evaluation (DistilBERT, SST-2)."""
    from src.evaluation import SentimentJudge

    return SentimentJudge(model_name, device="cpu")


def load_everything(config: dict) -> tuple[dict, dict]:
    """Load every model the page needs.

    Returns:
        ``(models, messages)``: the loaded models (None when missing), and a
        status message for each of them, shown in the sidebar.
    """
    url = weights_url(config)
    fudge = config["fudge"]
    generator = load_generator(config["model"]["name"])
    vocab = len(generator.tokenizer)
    judge, judge_msg = load_fudge_judge(fudge["judge_path"], url, vocab,
                                        fudge["emb_dim"], fudge["hidden_dim"])
    topic, topic_msg = load_fudge_judge(fudge["topic_judge_path"], url, vocab,
                                        fudge["emb_dim"], fudge["hidden_dim"])
    disc, disc_msg = load_pplm_discriminator(config["pplm"]["discriminator_path"], url,
                                             generator.model.config.n_embd)
    try:
        sentiment = load_sentiment_judge(config["evaluation"]["sentiment_model"])
        sentiment_msg = "loaded"
    except Exception as err:   # e.g. no internet on first run
        sentiment, sentiment_msg = None, f"could not be loaded ({err})"
    models = {"generator": generator, "judge": judge, "topic_judge": topic,
              "discriminator": disc, "sentiment": sentiment}
    messages = {"FUDGE sentiment judge": judge_msg, "FUDGE food judge": topic_msg,
                "PPLM discriminator": disc_msg, "DistilBERT judge": sentiment_msg}
    return models, messages


# ---------------------------------------------------------------------------
# Small display helpers
# ---------------------------------------------------------------------------

def highlight_food(text: str) -> str:
    """HTML for ``text`` with every food word highlighted.

    The text is escaped first, so whatever GPT-2 writes is shown as text and
    never interpreted as HTML.
    """
    escaped = html.escape(text)
    return _FOOD_RE.sub(
        lambda m: f"<mark style='background:#fde68a;border-radius:3px'>{m.group(0)}</mark>",
        escaped)


def show_text(result: Result) -> None:
    """Prompt in bold, continuation after it, food words highlighted."""
    prefix = ""
    if result.gpt2_prefix:
        prefix = (f"<span style='color:#9ca3af'>[GPT-2 also saw: "
                  f"“{html.escape(result.gpt2_prefix.strip())}”]</span> ")
    st.markdown(
        f"<div style='font-size:1.1rem;line-height:1.6'>{prefix}"
        f"<b>{html.escape(result.prompt)}</b>{highlight_food(result.continuation)}</div>",
        unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------

def main() -> None:
    """Build the page: sidebar controls, prompt box, generated texts, scores."""
    try:
        config = load_config(CONFIG_PATH)
    except Exception as err:
        st.error(f"Could not read the config file `{CONFIG_PATH}`: {err}")
        st.stop()
    demo_cfg = config.get("demo", {})

    st.title("Steering GPT-2: sentiment and topic control")
    st.caption("GPT-2 small is frozen. The methods only change how it picks words: "
               "a prompt prefix, FUDGE (a small judge re-weights the next-token "
               "candidates) or PPLM (gradients nudge GPT-2's memory).")

    try:
        models, messages = load_everything(config)
    except Exception as err:
        st.error("GPT-2 could not be loaded. The first run downloads it from "
                 f"Hugging Face, so an internet connection is needed. Details: {err}")
        st.stop()
    tokenizer = models["generator"].tokenizer

    # ---------------- sidebar: method and controls ----------------
    with st.sidebar:
        st.header("Method")
        available = {
            m: (m not in FUDGE_METHODS or models["judge"] is not None)
            and (m != PPLM_METHOD or models["discriminator"] is not None)
            for m in METHODS
        }
        method = st.selectbox(
            "Generation method", METHODS, index=METHODS.index("FUDGE + prefix")
            if available["FUDGE + prefix"] else 1,
            format_func=lambda m: m if available[m] else f"{m} (weights missing)")
        if not available[method]:
            st.warning("This method needs weights that are not available. "
                       "See *Model files* below.")

        st.header("Controls")
        sentiment = st.radio("Sentiment", ["Positive", "Negative", "No control"],
                             horizontal=True)
        food = st.checkbox("Also talk about food", value=False)
        strength = st.slider("λ sentiment (FUDGE strength)", 0.0, 10.0, 3.0, 0.5,
                             help="0 switches the judge off; higher steers harder "
                                  "but costs fluency.",
                             disabled=method not in FUDGE_METHODS)
        food_strength = st.slider("λ food (FUDGE strength)", 0.0, 10.0, 3.0, 0.5,
                                  disabled=method not in FUDGE_METHODS or not food)
        pplm_stepsize = st.select_slider("PPLM step size", [0.01, 0.02, 0.04, 0.08],
                                         value=0.02, disabled=method != PPLM_METHOD)
        max_tokens_default = 20 if method == PPLM_METHOD else 40
        max_new_tokens = st.slider("New tokens", 5, 80, max_tokens_default, 5)
        seed = st.number_input("Seed", 0, 10_000, 0, help="Same seed = same text.")
        compare = st.checkbox("Compare with plain GPT-2 (same seed)", value=True)

        with st.expander("Model files"):
            for name, msg in messages.items():
                ok = "✅" if "could not" not in msg and "not found" not in msg else "⚠️"
                st.markdown(f"{ok} **{name}**: {msg}")
            st.caption("Train them with `python -m src.training` or set "
                       "`CTG_WEIGHTS_URL` to a folder that holds the `.pt` files.")

    # ---------------- prompt and examples ----------------
    examples = demo_cfg.get("examples", config["prompts"])
    if "prompt" not in st.session_state:
        st.session_state.prompt = examples[0]

    st.write("**Example prompts** (click to use one):")
    cols = st.columns(len(examples))
    for col, example in zip(cols, examples):
        if col.button(example, width="stretch"):
            st.session_state.prompt = example

    prompt = st.text_area("Prompt", key="prompt", max_chars=MAX_PROMPT_CHARS, height=80)
    go = st.button("Generate", type="primary", disabled=not available[method])

    if not go:
        st.info("Pick a method and controls on the left, then press **Generate**.")
        show_performance(models)
        return

    # ---------------- validation and generation ----------------
    error = validate_prompt(prompt, tokenizer)
    if error:
        st.error(error)
        return
    prompt = prompt.rstrip()   # GPT-2 expects the next token to bring its own space

    settings = Settings(method=method, sentiment=sentiment, food=food,
                        strength=strength, food_strength=food_strength,
                        pplm_stepsize=pplm_stepsize, max_new_tokens=max_new_tokens,
                        seed=int(seed))
    runs = [settings]
    if compare and method != "Plain GPT-2":
        runs.insert(0, Settings(method="Plain GPT-2", max_new_tokens=max_new_tokens,
                                seed=int(seed)))

    results = []
    for run in runs:
        with st.spinner(f"Generating with {run.method}..."):
            try:
                results.append(generate(models, prompt, run, config))
            except ValueError as err:          # missing weights, bad settings
                st.error(str(err))
            except Exception as err:           # anything unexpected: keep the page alive
                st.error(f"{run.method} failed: {err}")
    if not results:
        return

    show_results(results, models, sentiment)
    show_performance(models, results)


def show_results(results: list, models: dict, sentiment: str) -> None:
    """Texts side by side, then the judges' scores."""
    tokenizer = models["generator"].tokenizer
    st.subheader("Generated text")
    for col, result in zip(st.columns(len(results)), results):
        with col:
            st.markdown(f"**{result.method}**")
            show_text(result)
            for note in result.notes:
                st.warning(note)

    st.subheader("Judge scores")
    st.caption("DistilBERT (SST-2) is the independent judge used in the evaluation; it "
               "never steers generation. The FUDGE judges' curves show their guess "
               "after every token: where the text turned positive or towards food.")

    # 1) Independent judge: one label + confidence per text, as a bar chart of P(positive).
    rows = []
    for r in results:
        full = r.prompt + r.continuation
        row = {"method": r.method, "food words": len(_FOOD_RE.findall(r.continuation))}
        if models["sentiment"] is not None:
            pred = models["sentiment"].score([full])[0]
            p_pos = pred["score"] if pred["label"] == "POSITIVE" else 1 - pred["score"]
            row.update({"DistilBERT label": pred["label"], "P(positive)": round(p_pos, 3)})
        if models["judge"] is not None:
            _, probs = judge_trajectory(models["judge"], tokenizer, full)
            row["FUDGE judge, final P(positive)"] = round(probs[-1], 3) if probs else None
        if models["topic_judge"] is not None:
            _, probs = judge_trajectory(models["topic_judge"], tokenizer, full)
            row["food judge, final P(food)"] = round(probs[-1], 3) if probs else None
        rows.append(row)
    table = pd.DataFrame(rows).set_index("method")

    left, right = st.columns(2)
    with left:
        if "P(positive)" in table:
            st.markdown("**P(positive) according to DistilBERT**")
            st.bar_chart(table["P(positive)"], horizontal=True, height=180)
        else:
            st.warning("The DistilBERT judge is not loaded, so no independent score.")
        st.dataframe(table, width="stretch")
        if sentiment != "No control" and "DistilBERT label" in table:
            hit = table["DistilBERT label"].iloc[-1] == sentiment.upper()
            (st.success if hit else st.warning)(
                f"Target {sentiment.lower()}: the last text is judged "
                f"{table['DistilBERT label'].iloc[-1].lower()}.")

    # 2) FUDGE judges after every token, one line per method.
    with right:
        for key, label in [("judge", "FUDGE judge: P(positive) after each token"),
                           ("topic_judge", "Food judge: P(food) after each token")]:
            if models[key] is None:
                continue
            curves = {}
            for r in results:
                _, probs = judge_trajectory(models[key], tokenizer, r.prompt + r.continuation)
                curves[r.method] = pd.Series(probs)
            st.markdown(f"**{label}**")
            chart = pd.DataFrame(curves)
            chart.index.name = "token"
            st.line_chart(chart, height=200)


def show_performance(models: dict, results: list | None = None) -> None:
    """Inference time of each run and size of each loaded model."""
    st.subheader("Performance")
    if results:
        cols = st.columns(len(results))
        for col, r in zip(cols, results):
            col.metric(f"{r.method}: time", f"{r.seconds:.2f} s",
                       f"{r.tokens_per_second:.1f} tokens/s", delta_color="off")

    # The PyTorch module behind each loaded model (the wrappers keep it in
    # .model, the DistilBERT pipeline in .classifier.model).
    modules = {
        "GPT-2 small (generator)": models["generator"].model,
        "FUDGE sentiment judge": models["judge"],
        "FUDGE food judge": models["topic_judge"],
        "PPLM discriminator": models["discriminator"],
        "DistilBERT judge (evaluation only)":
            models["sentiment"].classifier.model if models["sentiment"] else None,
    }
    sizes = []
    for name, module in modules.items():
        if module is None:
            continue
        sizes.append({"model": name, "parameters (M)": round(count_parameters(module) / 1e6, 2),
                      "size (MB, float32)": round(size_mb(module), 1)})
    st.dataframe(pd.DataFrame(sizes).set_index("model"), width="stretch")
    st.caption("Device: CPU. Times include every step of the method (for FUDGE, the "
               "judge scores 50 candidates per token; PPLM runs 5 forward and backward "
               "passes per token, hence its speed).")


if __name__ == "__main__":
    main()
