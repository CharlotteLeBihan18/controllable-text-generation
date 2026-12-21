"""Download a sample of the Yelp Polarity dataset into data/raw/.

Usage (from the repository root):

    python data/scripts/download_data.py --n 20000

Yelp Polarity has 560,000 training reviews labelled 0 (negative) or
1 (positive). A sample is enough to train the FUDGE and PPLM classifiers.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from datasets import load_dataset


def main() -> None:
    """Download the dataset and save a shuffled sample as CSV."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=20000, help="number of reviews to keep")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    train = load_dataset("fancyzhx/yelp_polarity", split="train")
    # Shuffle with a fixed seed so everyone gets the same sample.
    sample = train.shuffle(seed=args.seed).select(range(args.n))

    out = Path("data/raw/yelp_polarity_sample.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    sample.to_pandas().to_csv(out, index=False)
    print(f"Saved {len(sample)} reviews to {out}")


if __name__ == "__main__":
    main()
