"""Everything the Streamlit demo (``app.py``) needs, apart from the page itself.

Kept out of ``app.py`` so it can be unit-tested without starting Streamlit:

* finding the judge weights on disk, or downloading them if they are missing;
* checking the user's prompt before generating;
* running one generation method and timing it;
* the judges' scores after every token, for the score chart;
* model sizes, for the performance panel.
"""

from __future__ import annotations

import os
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.nn as nn

if TYPE_CHECKING:   # only for type hints
    from transformers import PreTrainedTokenizerBase

# Names of the methods shown in the demo, in the order of the drop-down menu.
METHODS = [
    "Plain GPT-2",
    "Prompt prefix",
    "FUDGE",
    "FUDGE + prefix",
    "PPLM (slow on CPU)",
]

# Methods that need the FUDGE judges, and the one that needs the PPLM discriminator.
FUDGE_METHODS = {"FUDGE", "FUDGE + prefix"}
PPLM_METHOD = "PPLM (slow on CPU)"

# Limits that keep the demo responsive on a laptop CPU.
MAX_PROMPT_CHARS = 500
MAX_PROMPT_TOKENS = 100


# ---------------------------------------------------------------------------
# Judge weights: local file first, download second
# ---------------------------------------------------------------------------

def find_or_download(path: str | Path, base_url: str | None,
                     timeout: float = 60.0) -> tuple[Path | None, str]:
    """Return a local path to a weights file, downloading it if needed.

    The weights are not in git (they are too big), so the demo looks for them
    in this order:

    1. ``path`` itself, e.g. ``checkpoints/fudge_judge.pt`` after training;
    2. ``base_url + file name``, downloaded once into ``path``.

    Args:
        path: Where the file is expected (and where a download is saved).
        base_url: Folder URL the file can be downloaded from, ending with "/",
            or None/"" to disable downloads.
        timeout: Seconds before a download attempt is given up.

    Returns:
        ``(path, message)``. ``path`` is None if the file could not be found
        or downloaded; ``message`` says what happened, for the sidebar.
    """
    path = Path(path)
    if path.is_file():
        return path, f"loaded from `{path}`"
    if not base_url:
        return None, f"`{path}` not found and no download URL is set"

    url = base_url.rstrip("/") + "/" + path.name
    path.parent.mkdir(parents=True, exist_ok=True)
    # Download to a temporary name first, so an interrupted download never
    # leaves a half-written file that would be picked up next time.
    tmp = path.with_suffix(path.suffix + ".part")
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response, open(tmp, "wb") as f:
            while chunk := response.read(1 << 20):   # 1 MB at a time
                f.write(chunk)
        tmp.replace(path)
    except Exception as err:                        # network error, 404, disk full...
        tmp.unlink(missing_ok=True)
        return None, f"`{path}` not found and download from {url} failed ({err})"
    return path, f"downloaded from {url}"


def weights_url(config: dict) -> str | None:
    """Download folder for the weights: the ``CTG_WEIGHTS_URL`` environment
    variable if set (handy with Docker), else ``demo.weights_url`` in the config."""
    return os.environ.get("CTG_WEIGHTS_URL") or config.get("demo", {}).get("weights_url")


# ---------------------------------------------------------------------------
# Input checks
# ---------------------------------------------------------------------------

def validate_prompt(prompt: str, tokenizer: PreTrainedTokenizerBase | None = None) -> str | None:
    """Check the user's prompt before spending time on generation.

    Args:
        prompt: The text typed by the user.
        tokenizer: GPT-2's tokenizer, to check the length in tokens (optional).

    Returns:
        None if the prompt is fine, otherwise an error message to show.
    """
    if prompt is None or not prompt.strip():
        return "Please type a prompt for GPT-2 to continue."
    if len(prompt) > MAX_PROMPT_CHARS:
        return (f"The prompt is {len(prompt)} characters long; please keep it "
                f"under {MAX_PROMPT_CHARS}.")
    # Control characters (other than new lines and tabs) usually come from a
    # bad copy-paste and make GPT-2 produce garbage.
    if any(ord(c) < 32 and c not in "\n\t" for c in prompt):
        return "The prompt contains invisible control characters; please retype it."
    if tokenizer is not None:
        n_tokens = len(tokenizer.encode(prompt))
        if n_tokens > MAX_PROMPT_TOKENS:
            return (f"The prompt is {n_tokens} tokens long; please keep it under "
                    f"{MAX_PROMPT_TOKENS} tokens.")
    return None


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

class NegatedJudge(nn.Module):
    """Turns a "positive" judge into a "negative" one.

    The FUDGE judge outputs a logit for "positive"; flipping its sign gives
    the logit for "negative", since sigmoid(-z) = 1 - sigmoid(z). This lets
    ``fudge_generate`` steer towards negative text without a second judge.
    """

    def __init__(self, judge: nn.Module) -> None:
        """Wrap ``judge``, a trained positive-sentiment FUDGE judge."""
        super().__init__()
        self.judge = judge

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Logit for "negative" after every token: (batch, seq_len)."""
        return -self.judge(input_ids)


@dataclass
class Settings:
    """What the user chose in the sidebar."""

    method: str
    sentiment: str = "Positive"     # "Positive", "Negative" or "No control"
    food: bool = False              # also steer towards food?
    strength: float = 3.0           # λ of the sentiment judge (FUDGE)
    food_strength: float = 3.0      # λ of the food judge (FUDGE)
    pplm_stepsize: float = 0.02     # PPLM step size
    max_new_tokens: int = 40
    seed: int = 0


@dataclass
class Result:
    """One generated text and how long it took."""

    method: str
    prompt: str
    continuation: str
    seconds: float
    n_tokens: int
    gpt2_prefix: str = ""           # what only GPT-2 saw in front of the prompt
    notes: list[str] = field(default_factory=list)

    @property
    def tokens_per_second(self) -> float:
        """Generation speed, 0 if no time was measured."""
        return self.n_tokens / self.seconds if self.seconds > 0 else 0.0


def build_prefix(sentiment: str, food: bool) -> str:
    """The plain-language instruction used by the prompt-prefix methods,
    matching the ones in ``configs/config.yaml``."""
    if sentiment == "No control":
        return "Review about the food: " if food else ""
    about = " about the food" if food else ""
    return f"{sentiment} review{about}: "


def generate(models: dict, prompt: str, s: Settings, config: dict) -> Result:
    """Run one method on one prompt.

    Args:
        models: What ``app.py`` loaded: ``generator`` (GPT2Generator), and,
            when available, ``judge``, ``topic_judge`` (FudgeClassifier) and
            ``discriminator`` (PPLMDiscriminator).
        prompt: Validated user prompt.
        s: The user's settings.
        config: ``configs/config.yaml``.

    Returns:
        A ``Result``. Raises ``ValueError`` if the method needs weights that
        are not loaded.
    """
    from models.advanced import fudge_generate
    from models.pplm import bow_token_ids, pplm_generate
    from src.preprocessing import FOOD_WORDS

    gen = models["generator"]
    gen_kwargs = dict(config["generation"], max_new_tokens=s.max_new_tokens)
    use_prefix = s.method in {"Prompt prefix", "FUDGE + prefix"}
    prefix = build_prefix(s.sentiment, s.food) if use_prefix else ""
    notes: list[str] = []

    start = time.perf_counter()
    if s.method in {"Plain GPT-2", "Prompt prefix"}:
        text = gen.generate(prefix + prompt, s.seed, gen_kwargs)

    elif s.method in FUDGE_METHODS:
        if models.get("judge") is None:
            raise ValueError("FUDGE needs the sentiment judge weights (see the sidebar).")
        judges: list[tuple[nn.Module, float]] = []
        if s.sentiment != "No control":
            judge = models["judge"] if s.sentiment == "Positive" else NegatedJudge(models["judge"])
            judges.append((judge, s.strength))
        if s.food:
            if models.get("topic_judge") is None:
                notes.append("Food judge weights missing: food steering skipped.")
            else:
                judges.append((models["topic_judge"], s.food_strength))
        if not judges:   # nothing to steer: FUDGE with λ = 0 is top-k sampling
            judges.append((models["judge"], 0.0))
        text = fudge_generate(gen, judges[0][0], prompt, s.seed,
                              max_new_tokens=s.max_new_tokens,
                              top_k=config["generation"]["top_k"],
                              strength=judges[0][1], extra_judges=judges[1:],
                              gpt2_prefix=prefix)

    elif s.method == PPLM_METHOD:
        disc = models.get("discriminator") if s.sentiment != "No control" else None
        if s.sentiment != "No control" and disc is None:
            raise ValueError("PPLM needs the discriminator weights (see the sidebar).")
        bow = bow_token_ids(gen.tokenizer, FOOD_WORDS) if s.food else None
        p = config["pplm"]
        text = pplm_generate(gen, prompt, s.seed, discriminator=disc, bow_ids=bow,
                             max_new_tokens=s.max_new_tokens,
                             top_k=config["generation"]["top_k"],
                             stepsize=s.pplm_stepsize,
                             num_iterations=p["num_iterations"], gamma=p["gamma"],
                             kl_scale=p["kl_scale"], gm_scale=p["gm_scale"],
                             target=1.0 if s.sentiment == "Positive" else 0.0)
    else:
        raise ValueError(f"Unknown method: {s.method}")
    seconds = time.perf_counter() - start

    n_tokens = len(gen.tokenizer.encode(text)) if text else 0
    return Result(s.method, prompt, text, seconds, n_tokens, prefix, notes)


# ---------------------------------------------------------------------------
# Scores for the charts
# ---------------------------------------------------------------------------

@torch.no_grad()
def judge_trajectory(judge: nn.Module, tokenizer: PreTrainedTokenizerBase, text: str,
                     device: str = "cpu") -> tuple[list[str], list[float]]:
    """The judge's probability after every token of ``text``.

    This is exactly what FUDGE looks at while generating: after each token,
    "how likely is the finished text to have the attribute?". Plotting it
    shows where the text turned positive (or towards food).

    Args:
        judge: A ``FudgeClassifier``.
        tokenizer: GPT-2's tokenizer.
        text: Prompt + continuation.
        device: Where the judge lives.

    Returns:
        ``(tokens, probabilities)``, one entry per GPT-2 token.
    """
    ids = tokenizer.encode(text)
    if not ids:
        return [], []
    logits = judge(torch.tensor([ids], device=device))[0]
    probs = torch.sigmoid(logits).tolist()
    tokens = [tokenizer.decode([i]) for i in ids]
    return tokens, probs


def count_parameters(model: nn.Module) -> int:
    """Number of weights in a PyTorch model."""
    return sum(p.numel() for p in model.parameters())


def size_mb(model: nn.Module) -> float:
    """Memory taken by a model's weights and buffers, in megabytes."""
    n_bytes = sum(t.numel() * t.element_size()
                  for t in [*model.parameters(), *model.buffers()])
    return n_bytes / 1e6
