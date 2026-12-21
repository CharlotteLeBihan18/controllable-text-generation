"""Small helper functions shared by the whole project."""

from __future__ import annotations

import random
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
