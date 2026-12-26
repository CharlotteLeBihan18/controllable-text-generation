# CPU re-run of the main experiment and the ablations

The CSV files from the original GPU runs (Colab, T4) were lost when the Colab
session ended. This folder holds a re-run on CPU of the six non-PPLM methods
of the main experiment and of all four FUDGE ablations, so the analysis can be
checked from real files.

- Same code, config, prompts (20) and seeds: 200 texts per main method,
  100 per ablation setting.
- Same trained judges: the `judges-v1` release. The two judges trained on
  16 and 32 tokens (judge-length ablation) were retrained on CPU with the
  same settings and seed; their training curves are in `history_*.csv`.
- Commands: `python -m src.experiments --part main`, `--part train`,
  `--part ablations`, then `--part analyze`.

The texts are not identical to the GPU run: sampling draws different random
numbers on CPU and GPU even with the same seed. So the numbers move a little.
Every one stays inside the reported 95% confidence interval, and every
conclusion of the report holds.

| Method | Reported (GPU) | CPU re-run |
|---|---|---|
| Plain GPT-2, positive | 0.48 [0.41–0.55] | 0.50 [0.43–0.57] |
| Prompt prefix, positive | 0.71 [0.64–0.77] | 0.705 [0.64–0.77] |
| FUDGE λ = 3, positive | 0.62 [0.55–0.69] | 0.68 [0.615–0.745] |
| FUDGE + prefix, positive | 0.90 [0.86–0.94] | 0.875 [0.83–0.92] |
| Food prefix, positive and food | 0.57 [0.50–0.64] | 0.60 [0.53–0.67] |
| FUDGE two judges, positive and food | 0.31 [0.24–0.37] | 0.26 [0.20–0.32] |

Significance tests (paired permutation, 10,000 permutations):

| Comparison | Reported | CPU re-run |
|---|---|---|
| FUDGE + prefix vs prefix | +0.195, p < 0.001 | +0.17, p < 0.001 |
| FUDGE + prefix vs FUDGE | +0.28, p < 0.001 | +0.195, p < 0.001 |
| FUDGE vs prefix | −0.085, p = 0.064 | −0.025, p = 0.67 |
| FUDGE two judges vs food prefix (both) | −0.265, p < 0.001 | −0.34, p < 0.001 |

Ablations, positive rate (perplexity for top-k), 100 texts per setting:

| Setting | Reported (GPU) | CPU re-run |
|---|---|---|
| λ = 0 / 1 / 2 / 3 / 5 / 10 | 0.43 / 0.58 / 0.67 / 0.59 / 0.71 / 0.68 | 0.43 / 0.66 / 0.61 / 0.63 / 0.62 / 0.67 |
| top-k = 5 / 10 / 50 / 200, perplexity | 9.1 / 11.6 / 22.2 / 30.8 | 8.4 / 11.3 / 21.6 / 32.2 |
| judge trained on 16 / 32 / 64 tokens | 0.71 / 0.66 / 0.59 | 0.70 / 0.70 / 0.63 |
| food λ = 0 / 1 / 3 / 6, food rate | 0.15 / 0.26 / 0.42 / 0.50 | 0.17 / 0.27 / 0.41 / 0.46 |
| food judge only (λ = 3), positive / food | 0.59 / 0.41 | 0.46 / 0.36 |

The patterns of the report hold: switching the judge on gives most of the
gain, top-k drives perplexity and not control, judges trained on short
prefixes are at least as good, and the food rate rises smoothly with the food
λ. One number moves outside its interval: with the food judge alone, the
positive rate is 0.46 here against 0.59 reported. With no sentiment judge,
this setting is close to plain sampling (0.43 at λ = 0), so 0.46 is the more
plausible value.

Files:

- `main.csv`: the 1,200 texts with their scores (judge label and confidence,
  perplexity under GPT-2 medium).
- `ablations.csv`: the 1,600 ablation texts with their scores.
- `analysis.md`: confidence intervals, tests, ablation tables, error types and examples.
- `errors.csv`: the 376 failed texts of the five steered methods, each with
  its automatic error type.

PPLM is not in this re-run yet (it needs a GPU), so the PPLM rows of the
report and its 115 repetition failures come from the original run only.
