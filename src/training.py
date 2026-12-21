"""Train the FUDGE judge on Yelp review prefixes.

Usage (from the repository root, after downloading the data):

    python data/scripts/download_data.py --n 50000
    python -m src.training --config configs/config.yaml

The trained weights are saved to ``checkpoints/fudge_judge.pt`` (not committed
to git: model files are too big for GitHub).

Training follows the standard PyTorch loop:  forward -> loss -> backward -> step.
The one twist is the **mask**: reviews are padded to the same length with
filler tokens, and the judge must not be graded on the filler.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split

from models.advanced import FudgeClassifier
from models.utils import get_device, load_config, set_seed
from src.preprocessing import load_reviews, tokenize_reviews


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


def train_judge(config: dict) -> tuple[FudgeClassifier, list[dict[str, float]]]:
    """Train the judge with the settings in ``config["fudge"]``.

    Args:
        config: Settings loaded from ``configs/config.yaml``.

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
                            tokenizer, cfg["max_length"])
    print(f"{len(df)} reviews, {data['labels'].mean():.1%} positive")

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


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Train the FUDGE judge.")
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    model, _ = train_judge(config)
    path = Path(config["fudge"]["judge_path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
    print(f"Saved the judge to {path}")


if __name__ == "__main__":
    main()
