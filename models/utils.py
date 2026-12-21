"""Small helper functions shared by the whole project."""

from __future__ import annotations

import inspect
import random
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def set_seed(seed: int) -> None:
    """Fix every source of randomness so results can be reproduced.

    Text generation with sampling draws random numbers. Python, NumPy and
    PyTorch each have their own random number generator, so we seed all three.

    Args:
        seed: Any integer. The same seed always gives the same random numbers.
    """
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)  # seeds the CPU generator
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)  # seeds every GPU generator
    except ImportError:  # lets the tests run without PyTorch installed
        pass


def get_device() -> str:
    """Return "cuda" if a GPU is available (e.g. on Colab), else "cpu"."""
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def load_config(path: str | Path = "configs/config.yaml") -> dict[str, Any]:
    """Read a YAML config file and return it as a Python dictionary.

    Args:
        path: Path to the YAML file.

    Returns:
        The settings, e.g. ``config["generation"]["top_k"]``.
    """
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


@lru_cache(maxsize=None)
def _cache_argument_name(model_class: type) -> str:
    """Return the name ``model_class.forward`` uses for the key/value cache.

    Recent versions of transformers renamed ``past_key_values`` to ``cache``
    (the old name still works but prints a deprecation warning). Looking at
    the signature once per class keeps the code working on both.
    """
    params = inspect.signature(model_class.forward).parameters
    return "cache" if "cache" in params else "past_key_values"


def cache_kwargs(model: Any, past: Any) -> dict[str, Any]:
    """Keyword arguments that pass the key/value cache ``past`` to ``model``.

    Args:
        model: A Hugging Face causal language model (e.g. GPT-2).
        past: The cache returned by the previous call, or ``None`` at the start.

    Returns:
        ``{"cache": past}`` or ``{"past_key_values": past}``, depending on the
        installed transformers version.
    """
    return {_cache_argument_name(type(model)): past}
