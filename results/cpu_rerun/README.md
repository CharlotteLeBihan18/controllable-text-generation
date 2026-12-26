# CPU re-run of the main experiment

The CSV files from the original GPU runs (Colab, T4) were lost when the Colab
session ended. This folder holds a re-run of the six non-PPLM methods of the
main experiment on CPU, so the analysis can be checked from real files.

- Same code, config, prompts (20) and seeds (10): 200 texts per method.
- Same trained judges: the `judges-v1` release.
- Commands: `python -m src.experiments --part main`, then `--part analyze`.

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

Files:

- `main.csv`: the 1,200 texts with their scores (judge label and confidence,
  perplexity under GPT-2 medium).
- `analysis.md`: confidence intervals, tests, error types and examples.
- `errors.csv`: the 376 failed texts of the five steered methods, each with
  its automatic error type.

PPLM is not in this re-run yet (it needs a GPU), so the PPLM rows of the
report and its 115 repetition failures come from the original run only.
