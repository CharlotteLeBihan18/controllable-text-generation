"""Draw the report's figures from the numbers reported in the README.

Run from the repository root:  python report/figures/make_figures.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt  # noqa: E402  (must come after matplotlib.use)

OUT = Path(__file__).parent
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2")
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.edgecolor": TEXT2,
    "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "savefig.bbox": "tight",
})


def save(fig, name: str) -> None:
    """Save a figure as PDF (for the report) and PNG (for the README)."""
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=200)


def tradeoff() -> None:
    """Positive rate vs median perplexity, 200 texts per method, 95% CIs."""
    rows = [  # name, positive, lo, hi, perplexity
        ("Plain GPT-2", 0.48, 0.41, 0.55, 16.8),
        ("Prompt prefix", 0.71, 0.64, 0.77, 18.5),
        ("FUDGE $\\lambda$=3", 0.62, 0.55, 0.69, 21.6),
        ("FUDGE + prefix", 0.90, 0.86, 0.94, 23.5),
        ("PPLM (step 0.02)", 0.61, 0.54, 0.67, 20.7),
    ]
    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    for name, p, lo, hi, ppl in rows:
        ax.errorbar(ppl, p, yerr=[[p - lo], [hi - p]], fmt="o", color=BLUE,
                    ms=6, elinewidth=1.5, capsize=3, mec="white", mew=1.2)
        dx, ha = (0.25, "left")
        if name.startswith("PPLM"):
            dx, ha = (-0.25, "right")
        ax.annotate(name, (ppl + dx, p), va="center", ha=ha, color=TEXT, fontsize=8)
    ax.set_xlabel("Median perplexity under GPT-2 medium (lower = more fluent)")
    ax.set_ylabel("Share judged positive")
    ax.set_xlim(15.5, 26)
    ax.set_ylim(0.35, 1.0)
    save(fig, "tradeoff")
    plt.close(fig)


def ablations() -> None:
    """Three FUDGE ablations, 100 texts per setting, one measure per panel."""
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.2))
    lam = [0, 1, 2, 3, 5, 10]
    pos = [0.43, 0.58, 0.67, 0.59, 0.71, 0.68]
    axes[0].plot(range(len(lam)), pos, "-o", color=BLUE, lw=2, ms=5, mec="white")
    axes[0].set_xticks(range(len(lam)), [str(x) for x in lam])
    axes[0].set_xlabel("$\\lambda$ (sentiment judge)")
    axes[0].set_ylabel("Share positive")
    axes[0].set_ylim(0.3, 0.8)
    axes[0].set_title("(a) Strength vs control", fontsize=9)

    k = [5, 10, 50, 200]
    ppl = [9.1, 11.6, 22.2, 30.8]
    axes[1].plot(range(len(k)), ppl, "-o", color=BLUE, lw=2, ms=5, mec="white")
    axes[1].set_xticks(range(len(k)), [str(x) for x in k])
    axes[1].set_xlabel("top-$k$ candidates re-scored")
    axes[1].set_ylabel("Median perplexity")
    axes[1].set_ylim(0, 35)
    axes[1].set_title("(b) top-$k$ vs fluency", fontsize=9)

    fl = [0, 1, 3, 6]
    food = [0.15, 0.26, 0.42, 0.50]
    axes[2].plot(range(len(fl)), food, "-o", color=BLUE, lw=2, ms=5, mec="white")
    axes[2].set_xticks(range(len(fl)), [str(x) for x in fl])
    axes[2].set_xlabel("$\\lambda$ (food judge)")
    axes[2].set_ylabel("Share mentioning food")
    axes[2].set_ylim(0, 0.6)
    axes[2].set_title("(c) Food judge vs topic", fontsize=9)
    fig.tight_layout(w_pad=1.5)
    save(fig, "ablations")
    plt.close(fig)


def error_types() -> None:
    """Automatic error types per method (574 failures out of 1,600 texts)."""
    methods = ["Prompt prefix", "FUDGE", "FUDGE + prefix", "PPLM",
               "Food prefix", "FUDGE two judges", "PPLM food words"]
    types = {
        "Clearly negative": ([56, 67, 12, 65, 52, 54, 0], BLUE),
        "Neutral / mixed": ([3, 9, 6, 14, 4, 13, 0], ORANGE),
        "Positive, no food": ([0, 0, 0, 0, 30, 72, 0], AQUA),
        "Repetition": ([0, 0, 0, 0, 0, 0, 115], VIOLET),
        "Incoherent": ([0, 0, 2, 0, 0, 0, 0], MAGENTA),
    }
    fig, ax = plt.subplots(figsize=(6.2, 2.6))
    left = [0] * len(methods)
    y = list(range(len(methods)))[::-1]
    for name, (vals, col) in types.items():
        ax.barh(y, vals, left=left, color=col, height=0.62, label=name,
                edgecolor="white", linewidth=1.0)
        left = [a + b for a, b in zip(left, vals)]
    for yi, tot in zip(y, left):
        ax.text(tot + 2, yi, str(tot), va="center", fontsize=8, color=TEXT)
    ax.set_yticks(y, methods)
    ax.set_xlabel("Failed texts (out of 200 per method)")
    ax.set_xlim(0, 160)
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, fontsize=7.5, loc="lower center", ncol=5,
              bbox_to_anchor=(0.45, 1.0), handlelength=1.2, columnspacing=1.0)
    save(fig, "error_types")
    plt.close(fig)


def hand_read() -> None:
    """Sample of 153 non-repetition failures, sorted by an AI assistant."""
    cats = [("Off-domain drift", 100), ("Mixed review", 15),
            ("Food missed by word list", 14), ("Sentiment judge mistake", 11),
            ("Genuine negative review", 9), ("Positive, not about food", 3),
            ("Incoherent", 1)]
    fig, ax = plt.subplots(figsize=(4.6, 2.3))
    y = list(range(len(cats)))[::-1]
    ax.barh(y, [c for _, c in cats], color=BLUE, height=0.62)
    for yi, (_, c) in zip(y, cats):
        ax.text(c + 1.5, yi, f"{c} ({c / 153:.0%})", va="center", fontsize=8, color=TEXT)
    ax.set_yticks(y, [n for n, _ in cats])
    ax.set_xlim(0, 125)
    ax.set_xlabel("Texts in the sorted sample (n = 153)")
    ax.grid(axis="y", visible=False)
    save(fig, "hand_read")
    plt.close(fig)


if __name__ == "__main__":
    tradeoff()
    ablations()
    error_types()
    hand_read()
