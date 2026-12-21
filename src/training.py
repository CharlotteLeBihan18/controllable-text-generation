"""Train the classifiers that steer generation.

Usage (from the repository root, after downloading the data):

    python data/scripts/download_data.py --n 50000
    python -m src.training --config configs/config.yaml               # FUDGE sentiment judge
    python -m src.training --config configs/config.yaml --what topic  # FUDGE food judge
    python -m src.training --config configs/config.yaml --what pplm   # PPLM discriminator

Weights are saved under ``checkpoints/`` (not committed to git: model files
are too big for GitHub).

Training follows the standard PyTorch loop:  forward -> loss -> backward -> step.
The one twist is the **mask**: reviews are padded to the same length with
filler tokens, and the judge must not be graded on the filler.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split

from models.advanced import FudgeClassifier
from models.pplm import PPLMDiscriminator, mean_hidden_states
from models.utils import get_device, load_config, set_seed
from src.preprocessing import load_reviews, mentions_food, tokenize_reviews

if TYPE_CHECKING:   # only for type hints
    from models.baseline import GPT2Generator


def masked_bce_loss(logits: torch.Tensor, labels: torch.Tensor,
                    mask: torch.Tensor) -> torch.Tensor:
    """Binary cross-entropy averaged over the real (non-padding) tokens.

    Args:
        logits: Judge outputs, shape (batch, seq_len), one per prefix.
        labels: 0.0 or 1.0 per review, shape (batch,).
        mask: 1 for a real token, 0 for padding, shape (batch, seq_len).

    Returns:
        A single number: the average loss over all real prefixes.
    """
    # Every prefix of a review gets the label of the whole review.
    targets = labels.unsqueeze(1).expand_as(logits)        # (batch, seq_len)
    # BCEWithLogitsLoss applies the sigmoid itself (more stable than doing it
    # ourselves). reduction="none" keeps one loss per token so we can mask it.
    per_token = nn.functional.binary_cross_entropy_with_logits(
        logits, targets, reduction="none")
    mask = mask.float()
    return (per_token * mask).sum() / mask.sum()           # padding counts for 0


@torch.no_grad()
def evaluate(model: FudgeClassifier, loader: DataLoader, device: str,
             prefix_lengths: tuple[int, ...] = (5, 10, 20)) -> dict[str, float]:
    """Accuracy of the judge on full reviews and on short prefixes.

    FUDGE uses the judge on *unfinished* texts, so accuracy after only a few
    tokens matters as much as accuracy on the full review.

    Args:
        model: The judge.
        loader: Validation data.
        device: "cuda" or "cpu".
        prefix_lengths: Prefix sizes (in tokens) to report.

    Returns:
        ``{"acc_full": ..., "acc_5": ..., "acc_10": ..., ...}``.
    """
    model.eval()
    correct = {name: 0 for name in ["full", *map(str, prefix_lengths)]}
    count = 0
    for ids, mask, y in loader:
        ids, mask, y = ids.to(device), mask.to(device), y.to(device)
        logits = model(ids)
        rows = torch.arange(len(ids), device=device)
        last = mask.sum(dim=1) - 1                    # index of each review's last real token
        positions = {"full": last}
        for n in prefix_lengths:                      # after n tokens (or the end if shorter)
            positions[str(n)] = torch.clamp(last, max=n - 1)
        for name, pos in positions.items():
            predicted = (logits[rows, pos] > 0).float()   # logit > 0  <=>  P(positive) > 0.5
            correct[name] += (predicted == y).sum().item()
        count += len(y)
    return {f"acc_{name}": c / count for name, c in correct.items()}


def train_judge(config: dict, attribute: str = "sentiment", max_length: int | None = None
                ) -> tuple[FudgeClassifier, list[dict[str, float]]]:
    """Train a FUDGE judge with the settings in ``config["fudge"]``.

    Args:
        config: Settings loaded from ``configs/config.yaml``.
        attribute: What the judge predicts about the finished text:
            "sentiment" (is it positive?) or "topic" (will it mention food?).
        max_length: Tokens kept per review; ``config["fudge"]["max_length"]``
            if None. A shorter length means the judge only ever sees the
            start of reviews (used in the ablations).

    Returns:
        The trained judge and one line of metrics per epoch.
    """
    from transformers import AutoTokenizer  # imported here so tests run without it

    cfg = config["fudge"]
    set_seed(cfg["train_seed"])
    device = get_device()
    print(f"Using device: {device}")

    # 1) Data: GPT-2 token ids, mask and label for every review.
    tokenizer = AutoTokenizer.from_pretrained(config["model"]["name"])
    tokenizer.pad_token = tokenizer.eos_token          # GPT-2 has no pad token
    df = load_reviews(cfg["data_path"])
    data = tokenize_reviews(df["text"].tolist(), df["label"].tolist(),
                            tokenizer, max_length or cfg["max_length"])
    if attribute == "topic":
        # Label = does the review mention food within the 64 tokens the judge
        # sees? Every prefix gets that label, so the judge learns to predict
        # whether food words are COMING, which is FUDGE's topic control.
        kept = tokenizer.batch_decode(data["input_ids"] * data["mask"],
                                      skip_special_tokens=True)
        data["labels"] = torch.tensor([float(mentions_food(t)) for t in kept])
    print(f"{len(df)} reviews, {data['labels'].mean():.1%} labelled 1 ({attribute})")

    # 2) Keep 10% aside to check the judge on reviews it never trained on.
    dataset = TensorDataset(data["input_ids"], data["mask"], data["labels"])
    n_val = len(dataset) // 10
    train_set, val_set = random_split(
        dataset, [len(dataset) - n_val, n_val],
        generator=torch.Generator().manual_seed(cfg["train_seed"]))
    train_loader = DataLoader(train_set, batch_size=cfg["batch_size"], shuffle=True)
    val_loader = DataLoader(val_set, batch_size=256)

    # 3) Model and optimizer.
    model = FudgeClassifier(len(tokenizer), cfg["emb_dim"], cfg["hidden_dim"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"])

    # 4) The training loop.
    history = []
    for epoch in range(cfg["epochs"]):
        model.train()
        total = 0.0
        for ids, mask, y in train_loader:
            ids, mask, y = ids.to(device), mask.to(device), y.to(device)
            loss = masked_bce_loss(model(ids), y, mask)   # forward + loss
            optimizer.zero_grad()                         # clear old gradients
            loss.backward()                               # compute new gradients
            optimizer.step()                              # update the weights
            total += loss.item()
        metrics = {"epoch": epoch + 1, "train_loss": total / len(train_loader),
                   **evaluate(model, val_loader, device)}
        history.append(metrics)
        print("  ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}"
                        for k, v in metrics.items()))
    return model, history


def train_pplm_discriminator(config: dict, generator: GPT2Generator | None = None
                             ) -> tuple[PPLMDiscriminator, list[dict[str, float]]]:
    """Train PPLM's sentiment discriminator with ``config["pplm"]`` settings.

    Two stages, because GPT-2 stays frozen:
      1. Run GPT-2 once over every review and keep the average of its last
         hidden states (one 768-number vector per review).
      2. Train a single linear layer on those vectors: logistic regression.

    Args:
        config: Settings loaded from ``configs/config.yaml``.
        generator: An already loaded ``GPT2Generator`` (loaded here if None).

    Returns:
        The trained discriminator and one line of metrics per epoch.
    """
    from models.baseline import GPT2Generator

    cfg = config["pplm"]
    set_seed(cfg["train_seed"])
    device = get_device()
    generator = generator or GPT2Generator(config["model"]["name"], device)
    tokenizer, gpt2 = generator.tokenizer, generator.model

    # 1) GPT-2 features for every review.
    df = load_reviews(config["fudge"]["data_path"]).iloc[:cfg["n_reviews"]]
    data = tokenize_reviews(df["text"].tolist(), df["label"].tolist(),
                            tokenizer, config["fudge"]["max_length"])
    features = []
    for start in range(0, len(df), 128):
        ids = data["input_ids"][start:start + 128].to(device)
        mask = data["mask"][start:start + 128].to(device)
        features.append(mean_hidden_states(gpt2, ids, mask).cpu())
    features = torch.cat(features)                       # (n_reviews, 768)
    print(f"Features: {tuple(features.shape)}")

    # 2) Logistic regression on the features.
    dataset = TensorDataset(features, data["labels"])
    n_val = len(dataset) // 10
    train_set, val_set = random_split(
        dataset, [len(dataset) - n_val, n_val],
        generator=torch.Generator().manual_seed(cfg["train_seed"]))
    train_loader = DataLoader(train_set, batch_size=64, shuffle=True)
    val_x, val_y = (torch.stack(t) for t in zip(*val_set))

    disc = PPLMDiscriminator(features.shape[1]).to(device)
    optimizer = torch.optim.Adam(disc.parameters(), lr=cfg["learning_rate"])
    history = []
    for epoch in range(cfg["epochs"]):
        disc.train()
        total = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            loss = nn.functional.binary_cross_entropy_with_logits(disc(x), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()
        disc.eval()
        with torch.no_grad():
            acc = ((disc(val_x.to(device)) > 0).float().cpu() == val_y).float().mean().item()
        history.append({"epoch": epoch + 1, "train_loss": total / len(train_loader),
                        "acc_full": acc})
        print(f"epoch={epoch + 1}  train_loss={history[-1]['train_loss']:.3f}  acc_full={acc:.3f}")
    return disc, history


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Train a steering classifier.")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--what", choices=["sentiment", "topic", "pplm"],
                        default="sentiment",
                        help="sentiment / topic = FUDGE judges, pplm = PPLM discriminator")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.what == "pplm":
        model, _ = train_pplm_discriminator(config)
        path = Path(config["pplm"]["discriminator_path"])
    else:
        model, _ = train_judge(config, attribute=args.what)
        key = "judge_path" if args.what == "sentiment" else "topic_judge_path"
        path = Path(config["fudge"][key])
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
    print(f"Saved to {path}")


if __name__ == "__main__":
    main()
