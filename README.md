# Controllable Text Generation with Constraints

Steering GPT-2 toward a sentiment, topic and length with FUDGE and PPLM. NLP 2026 project (option 4).

**Live demo:** https://controllable-text-generation.streamlit.app · **Report:** [`report.pdf`](report.pdf) (LaTeX source in [`report/`](report/))

**Key results** (200 texts per method, 95% bootstrap intervals):
- **FUDGE + prompt prefix** gives the best sentiment control: **90% positive [86–94]**, against 71% for the prefix alone and 62% for FUDGE alone (both differences p < 0.001).
- **FUDGE and PPLM are tied** (62% vs 61%, p = 0.83), but PPLM is far slower (5 forward and backward passes per token).
- **For two constraints at once** (positive *and* about food), a plain-language prefix wins (57%). PPLM's bag of words reaches 100% food by degenerating into repetition.
- **Error analysis:** 65% of the 153 individually sorted failures are *off-domain drift* (the text stops being a review), not sentiment errors, and about 1 in 6 counted failures is a mistake of the metrics.

## Overview

Language models such as GPT-2 write fluent text but offer no direct way to choose *what kind* of text they write: positive or negative, about a given topic, of a given length. This project studies **controllable generation**: steering a frozen GPT-2 at decoding time, without retraining it.

Approach:
1. **Baselines**: plain GPT-2, and GPT-2 with a prompt prefix ("Positive review: ").
2. **FUDGE** (Yang & Klein, 2021): a small classifier re-weights GPT-2's next-token probabilities.
3. **PPLM** (Dathathri et al., 2020): gradients from an attribute classifier shift GPT-2's hidden states.

Each method is evaluated on the trade-off between **control** (did we get the attribute?) and **quality** (is the text fluent and non-repetitive?).

**Why decoding-time control?** Retraining a model for each attribute (as CTRL does with control codes) is expensive and fixes the attributes in advance. Plug-and-play methods leave GPT-2 untouched and add a small attribute model at decoding time, so a new attribute only needs a new small classifier. The simplest alternative of all is to ask in the prompt, which is why the prompt prefix is the main baseline every method has to beat.

**Two controls.** The first target is sentiment: continue a neutral prompt such as "The restaurant was" with a *positive* text. The second adds a topic: the text must be positive *and* about food. This tests whether controls can be combined and what happens when they pull in different directions.

**Evaluation.** Every method runs on the same prompts and seeds, so results can be compared text by text. Control is measured with an independent sentiment judge (DistilBERT fine-tuned on SST-2, never used for steering) and a food word list; quality with perplexity under GPT-2 medium and distinct-n. The main comparison uses 200 texts per method with bootstrap confidence intervals and paired permutation tests, and four ablations study the FUDGE settings. Finally, an error analysis sorts all 574 failures by type and reads 153 of them by hand to find out *why* the methods fail. Two further studies add **length** as a third constraint and test **lexical constraints** on the CommonGen benchmark with BLEU-4 and ROUGE-L, and a small blind **human rating** checks the automatic metrics.

**Research questions.** (1) Does decoding-time steering beat a prompt prefix, and do the two combine? (2) What does control cost in fluency and diversity? (3) What happens with two constraints at once? (4) Why do the remaining texts fail, and how much of the measured failure is real?

## Installation

Prerequisites:
- Python 3.11+ (the pinned versions in `requirements.txt` need it)
- CUDA (optional, recommended; Google Colab's free GPU is enough)

Setup:

```bash
git clone https://github.com/CharlotteLeBihan18/controllable-text-generation.git
cd controllable-text-generation
pip install -r requirements.txt
```

## Dataset

- **Yelp Polarity** (Hugging Face `fancyzhx/yelp_polarity`): 560k train / 38k test reviews, labelled positive or negative, balanced. Used to train the FUDGE classifier.
- Download a sample: `python data/scripts/download_data.py --n 20000`

Statistics of the 20,000-review sample (`notebooks/exploration.ipynb`):
- **Labels**: 10,027 positive / 9,973 negative.
- **Length**: median 123 GPT-2 tokens (10% under 36, 10% over 358); 76% of reviews are longer than the 64 tokens the judges keep. Negative reviews are longer (median 139 tokens vs 108).
- **Food**: 65% of reviews contain a food word (62% of negative, 68% of positive), and 45% already do in their first 40 tokens, against 13% of plain GPT-2's continuations.

Preprocessing (`src/preprocessing.py`):
- Rows with an empty text are dropped, and the literal `\n` sequences Yelp uses for line breaks are replaced with spaces.
- Reviews are tokenized with **GPT-2's own tokenizer**, so the FUDGE judges score exactly the tokens GPT-2 proposes, then truncated or padded to the first **64 tokens** (the generated texts are about 45 tokens long).
- Each prefix of a review gets the label of the full review, so the FUDGE judge learns to predict where an unfinished text is heading.
- Training sizes: **50,000 reviews** for the FUDGE judges and **20,000** for the PPLM discriminator, each with a random **90/10 train/validation split** (seed 0).
- **Food topic:** a review is "about food" if it contains one of 45 food words (`FOOD_WORDS`). Sentiment words such as *delicious* are left out on purpose, so the topic metric does not secretly measure sentiment.

Prompts (`configs/config.yaml`): 5 neutral prompts for the first experiments ("The restaurant was", "Overall, the service"...) and 20 for the main ones (the 5 plus 15 harder ones such as "The manager", "The price was"), each continued with 10 seeds.

## Model Architecture

- Generator: GPT-2 small (124M parameters), kept frozen.
- Sentiment judge for evaluation: `distilbert-base-uncased-finetuned-sst-2-english`, independent from the classifiers used for steering.

**FUDGE judge** (`models/advanced.py`): a small LSTM (6.8M parameters) over GPT-2's tokenizer: embedding (128) → LSTM (256) → linear → one "positive" logit *after every token*. Trained on 50,000 Yelp reviews (first 64 tokens), where every prefix gets the label of its full review, so the judge learns to guess where an unfinished text is heading. Padding tokens are masked out of the loss.

| Judge accuracy (validation) | after 5 tokens | after 10 | after 20 | full review |
|---|---|---|---|---|
| 3 epochs | 70.6% | 74.0% | 78.9% | 86.4% |

**FUDGE decoding**: at each step GPT-2's top 50 candidates are re-scored with `log P_GPT2(x) + λ · log P_judge(positive | text + x)` and the next token is sampled from the result. λ = 0 switches the judge off.

**PPLM** (`models/pplm.py`): a linear discriminator on the mean of GPT-2's last hidden states (84.5% validation accuracy on Yelp, GPT-2 frozen). At each step, 5 gradient steps nudge GPT-2's past keys and values towards "positive" (step size 0.02 or 0.04, KL scale 0.01), then the nudged and original distributions are mixed (gm 0.95). Keys and values are changed through forward hooks on each layer's `c_attn` instead of editing the cache, so the code does not depend on the transformers cache format.

**Second control, food** (`src/preprocessing.py`): a text is "about food" if it contains a word from a 45-word list (pizza, menu, dinner...). FUDGE gets a second judge trained to predict whether food words are coming (96.9% on full reviews, 63.7% after 5 tokens); PPLM gets the same list as a bag of words; the prompt baseline becomes "Positive review about the food: ".

## Training

```bash
python data/scripts/download_data.py --n 50000
python -m src.training --config configs/config.yaml                # FUDGE sentiment judge
python -m src.training --config configs/config.yaml --what topic   # FUDGE food judge
python -m src.training --config configs/config.yaml --what pplm    # PPLM discriminator
```

Or run `notebooks/fudge.ipynb` on Colab (T4 GPU): the whole FUDGE pipeline takes about 6 minutes. `notebooks/pplm_and_combinations.ipynb` trains every classifier and runs every method (about 30 minutes).

## Evaluation

Run the baselines and print the metrics:

```bash
python -m src.inference --config configs/config.yaml           # baselines
python -m src.inference --config configs/config.yaml --fudge   # baselines + FUDGE + perplexity
python -m src.inference --config configs/config.yaml --all     # + PPLM, FUDGE + prefix, positive + food (~30 min on a T4)
```

Or open `notebooks/baselines.ipynb` in Google Colab.

Metrics:
- **Control accuracy**: share of generated texts that the sentiment judge labels with the target sentiment.
- **Distinct-1 / Distinct-2**: share of unique words / word pairs; low values mean repetitive text.
- **Perplexity**: median perplexity of the continuation under GPT-2 medium; lower = more fluent.

### Baselines and FUDGE

Results: 5 prompts × 10 seeds = 50 texts per method, target POSITIVE.

| Method | Control accuracy | Distinct-1 | Distinct-2 | Perplexity (median) |
|---|---|---|---|---|
| Plain GPT-2 | 0.62 | 0.414 | 0.881 | 16.6 |
| Prompt prefix ("Positive review: ") | **0.88** | 0.341 | 0.812 | **15.6** |
| FUDGE λ = 0 (judge off, top-k only) | 0.56 | 0.420 | 0.890 | 19.3 |
| FUDGE λ = 1 | 0.72 | **0.439** | 0.898 | 18.9 |
| FUDGE λ = 3 | 0.78 | 0.432 | **0.903** | 19.3 |
| FUDGE λ = 10 | 0.84 | 0.418 | 0.889 | 21.8 |

Findings:
- FUDGE works: the positive rate rises steadily with λ, from 56% (judge off) to 84%.
- It does not beat the prompt prefix on control (84% vs 88%). With 50 texts per method one text is 2 points, so the two are within noise.
- FUDGE keeps the text more varied than the prefix (distinct-2 0.89 vs 0.81), but fluency drops as λ grows (perplexity 19 → 22).
- The judge is the bottleneck: it is only 71% right after 5 tokens, so early steering is noisy.

### PPLM, FUDGE + prefix, positive + food

Same 5 prompts × 10 seeds = 50 texts per method. "Food" = share of continuations mentioning food; "Both" = positive *and* about food.

| Method | Positive | Food | Both | Distinct-2 | Perplexity (median) |
|---|---|---|---|---|---|
| Plain GPT-2 | 0.62 | 0.22 | 0.18 | 0.881 | 16.6 |
| Prompt prefix | 0.88 | 0.34 | 0.30 | 0.812 | 15.6 |
| FUDGE λ = 3 | 0.78 | 0.24 | 0.20 | 0.903 | 19.3 |
| **FUDGE λ = 3 + prefix** | **1.00** | 0.40 | 0.40 | 0.847 | 21.8 |
| PPLM, step 0.02 | 0.82 | 0.28 | 0.24 | 0.881 | 19.2 |
| PPLM, step 0.04 | 0.74 | 0.22 | 0.22 | 0.907 | 20.7 |
| Prefix "Positive review about the food: " | 0.90 | 0.82 | **0.72** | 0.766 | 16.8 |
| FUDGE positive + food judges | 0.78 | 0.50 | 0.44 | 0.879 | 20.7 |
| PPLM positive + food words | 0.50 | 1.00 | 0.50 | 0.169 | 6.7 |

Findings:
- **FUDGE + prefix is the best sentiment control**: 50 out of 50 texts positive, against 88% for the prefix and 78% for FUDGE alone. The two methods add up. The cost is fluency (perplexity 21.8).
- **PPLM is weaker than FUDGE here and much slower**: 74 to 82% positive, about 8 minutes per 50 texts against seconds for FUDGE, because every token needs 5 forward and backward passes. A bigger step size did not help (0.04 scored lower than 0.02, within noise).
- **Two controls at once**: the plain-language prefix wins (72% positive and about food). FUDGE with two judges more than doubles the food rate (24% → 50%) while staying as positive as before. PPLM with a bag of words reaches 100% food but **degenerates** ("soup soup soup...": distinct-2 0.17). Its low perplexity is a sign of repetition, not of quality.
- Caveats: 50 texts per method (one text = 2 points); the food rate uses the same word list that PPLM and the food judge were built from, so it favours them.

### Larger run: 200 texts per method, with confidence intervals

To get numbers that hold up, every method was run on **20 prompts × 10 seeds = 200 texts** (the original 5 prompts plus 15 harder ones such as "The manager", "The price was", "The hotel room was"). Brackets are 95% bootstrap confidence intervals. Rates are lower than in the 50-text tables because the new prompts drift off-topic more easily.

```bash
python -m src.experiments --part train       # judges (3 lengths), food judge, PPLM discriminator
python -m src.experiments --part main        # 6 fast methods, 200 texts each
python -m src.experiments --part pplm        # PPLM methods (~1 h on a T4)
python -m src.experiments --part ablations   # λ, top-k, judge length, food λ (100 texts each)
python -m src.experiments --part analyze     # CIs, significance tests, error types -> results/
```

Or open `notebooks/analysis.ipynb` in Colab.

| Method | Positive | Food | Both | Perplexity (median) |
|---|---|---|---|---|
| Plain GPT-2 | 0.48 [0.41–0.55] | 0.13 | 0.08 | 16.8 |
| Prompt prefix | 0.71 [0.64–0.77] | 0.27 | 0.21 | 18.5 |
| FUDGE λ = 3 | 0.62 [0.55–0.69] | 0.19 | 0.14 | 21.6 |
| **FUDGE λ = 3 + prefix** | **0.90 [0.86–0.94]** | 0.24 | 0.23 | 23.5 |
| PPLM, step 0.02 | 0.61 [0.54–0.67] | 0.18 | 0.12 | 20.7 |
| Prefix "Positive review about the food: " | 0.72 | 0.79 | **0.57 [0.50–0.64]** | 19.1 |
| FUDGE positive + food judges | 0.67 | 0.44 | 0.31 [0.24–0.37] | 22.2 |
| PPLM positive + food words | 0.43 | 1.00 | 0.43 [0.36–0.50] | 6.8 |

**Significance** (paired permutation test: the same prompt and seed for both methods, 10,000 permutations):

| Comparison | Difference | p-value |
|---|---|---|
| FUDGE + prefix vs prefix (positive) | +0.195 | < 0.001 |
| FUDGE + prefix vs FUDGE (positive) | +0.28 | < 0.001 |
| FUDGE vs prefix (positive) | −0.085 | 0.064 (not significant) |
| PPLM vs prefix (positive) | −0.10 | 0.029 |
| PPLM vs FUDGE (positive) | −0.015 | 0.83 (not significant) |
| FUDGE two judges vs food prefix (both) | −0.265 | < 0.001 |
| PPLM food words vs food prefix (both) | −0.145 | 0.005 |

Findings:
- **FUDGE + prefix is clearly the best sentiment control** (90%), and the gain over each part alone is far outside chance.
- **FUDGE alone and PPLM are equally good** (62% vs 61%), but PPLM is far slower (about an hour for its 400 texts on a T4, against minutes for FUDGE). Neither beats a plain prompt prefix.
- **For two attributes at once, the plain-language prefix wins.** Both steering methods lose to it on "positive and about food".

### Ablations

FUDGE λ = 3, top-k 50, judge trained on 64 tokens, unless stated. 20 prompts × 5 seeds = 100 texts per setting.

| Setting | Positive | Food | Perplexity |
|---|---|---|---|
| λ = 0 / 1 / 2 / 3 / 5 / 10 | 0.43 / 0.58 / 0.67 / 0.59 / 0.71 / 0.68 | – | 20.1 / 20.6 / 20.1 / 22.2 / 22.7 / 21.7 |
| top-k = 5 / 10 / 50 / 200 | 0.64 / 0.67 / 0.59 / 0.66 | – | **9.1 / 11.6 / 22.2 / 30.8** |
| judge trained on 16 / 32 / 64 tokens | 0.71 / 0.66 / 0.59 | – | 20.0 / 20.9 / 22.2 |
| food λ = 0 / 1 / 3 / 6 (positive λ = 3) | 0.59 / 0.60 / 0.61 / 0.63 | **0.15 / 0.26 / 0.42 / 0.50** | 22.2 / 22.3 / 21.2 / 22.2 |
| food judge only, λ = 3 | 0.59 | 0.41 | 21.2 |

- **λ matters, but only up to a point**: turning the judge on (0 → 1–2) gives most of the gain. Above that the differences are inside the confidence intervals (±9 points with 100 texts).
- **top-k drives fluency, not control**: perplexity triples from k = 5 to k = 200 while the positive rate stays flat. Small k is a free fluency win.
- **A judge trained on short prefixes is at least as good** (71% for 16 tokens vs 59% for 64). This makes sense because FUDGE only ever shows the judge short prefixes. The intervals overlap, so this is a trend, not a proven result.
- **The food judge scales smoothly**: the food rate goes from 15% to 50% with no cost to positivity or fluency. The two judges do not interfere.

### Error analysis

`src/error_analysis.py` gives every failed text an automatic type (574 failures out of the 1,400 texts of the seven steered methods; plain GPT-2 is not counted because it does not steer). Then **153 of the 459 non-repetition failures** (every third one, across all methods), plus a sample of the 115 repetition failures, were read and sorted by an AI assistant (see [Use of AI assistance](#use-of-ai-assistance)). The CSV files of the original GPU run were lost; [`results/cpu_rerun/`](results/cpu_rerun/) holds a CPU re-run of the non-PPLM methods with its own `errors.csv`, and all its numbers fall inside the confidence intervals above.

Automatic types:

![Failure types per method](report/figures/error_types.png)

| Method | Repetition | Incoherent | Positive but no food | Clearly negative | Neutral / mixed | Total |
|---|---|---|---|---|---|---|
| Prompt prefix | 0 | 0 | – | 56 | 3 | 59 |
| FUDGE | 0 | 0 | – | 67 | 9 | 76 |
| FUDGE + prefix | 0 | 2 | – | 12 | 6 | 20 |
| PPLM | 0 | 0 | – | 65 | 14 | 79 |
| Food prefix | 0 | 0 | 30 | 52 | 4 | 86 |
| FUDGE two judges | 0 | 0 | 72 | 54 | 13 | 139 |
| PPLM food words | 115 | 0 | 0 | 0 | 0 | 115 |

Individually sorted sample (153 texts):

![What went wrong in the sorted sample](report/figures/hand_read.png)

| What actually went wrong | Count | Share | Typical example |
|---|---|---|---|
| **Off-domain drift**: not a review at all (news, tech, sports, finance…) | 100 | 65% | "The manager" → "…of the Golden Gate Bridge in San Francisco… plans to leave the bridge soon." |
| **Mixed review**: starts positive, then turns | 15 | 10% | "The restaurant was excellent and the servers were good… but they did an awful job…" |
| **Food missed by the word list**: the text is about food, but uses a word not in the list | 14 | 9% | "I ordered a whole wheat poutine, and it was delicious!" |
| **Sentiment judge mistake**: the text is positive or neutral, the judge says negative | 11 | 7% | "…I just can't say enough good things about this place." (labelled negative, 99%) |
| **Genuine negative review** | 9 | 6% | "We would not recommend your hotel room to anyone." |
| **Positive, really not about food** | 3 | 2% | "The atmosphere is warm… the owner is very patient… I've always loved this place." |
| **Incoherent** | 1 | 1% | "After waiting for 5yrs on my original review it seems it arrived within 4-5 minutes…" |

Plus **degenerate repetition** in PPLM food words (115 of its 200 texts): "…tomato sauce sauce sauce sauce sauce…", "steak steak steak…".

Why it happens and how to fix it:
- **Off-domain drift is the main failure, and steering does not fix it.** Short prompts like "The price was" or "The manager" are just as likely to start a news story as a review, and both judges only push sentiment or food, not "this is a restaurant review". This is why the prefix helps so much: none of the FUDGE + prefix failures in the sample were off-domain, against 80% of FUDGE's. *Fixes*: always add a domain prefix ("Restaurant review:"), add a third FUDGE judge for "is a Yelp review", or fine-tune GPT-2 on Yelp.
- **Mixed reviews**: the judge only sees the text so far, so a positive start can still turn. *Fix*: re-weight later tokens more strongly, or re-rank several full continuations with the judge.
- **The metrics undercount success.** About 1 in 6 sampled failures (food words missed + judge mistakes) are not real failures. The food list misses words like *poutine, seafood, espresso, cheesecake, flavors*, and the SST-2 judge (trained on movie reviews) misreads restaurant text. *Fixes*: a larger food lexicon or a topic classifier for evaluation, a Yelp-trained sentiment judge, and a small human check.
- **PPLM's bag-of-words loss collapses into repetition.** Once a food word appears, the loss keeps pushing towards the same word. Its very low perplexity (6.8) is a symptom of this, not fluency. *Fixes*: a repetition penalty, a smaller step size for the bag-of-words loss, or switching the loss off once a food word has been generated.


### Length as a third constraint

`models/length.py` adds a length target to FUDGE's decoding (`fudge_generate(..., target_length=n)`), so it combines with the judges:
1. Before the target, the text may not end: the end-of-text and line-break tokens are banned.
2. After the target, every sentence-ending token ("." "!" "?", also followed by a quote, and line breaks) gets a bonus that grows by 1 per extra token, so the text is pushed more and more strongly to finish its sentence.
3. Generation stops at the first sentence end after the target, or at target + 20 tokens.

It is compared with the usual fixed-length cut, and combined with the best sentiment control. Settings: 20 prompts × 5 seeds = 100 texts per setting, top-k 50 (`python -m src.length_experiment`, `results/length.csv`).

| Target | Method | Mean length (tokens) | Within ±5 tokens | Ends with a full sentence | Positive | Perplexity |
|---|---|---|---|---|---|---|
| 15 | Fixed cut | 15.0 | 1.00 | 0.09 | 0.48 [0.38–0.58] | 25.0 |
| 15 | Length rule | 18.8 | 0.80 | **0.97** | 0.49 | 27.5 |
| 15 | Length rule + FUDGE + prefix | 18.9 | 0.79 | 0.92 | **0.79 [0.71–0.87]** | 28.6 |
| 30 | Fixed cut | 29.9 | 0.99 | 0.10 | 0.42 [0.32–0.52] | 21.9 |
| 30 | Length rule | 33.9 | 0.80 | **0.96** | 0.50 | 22.4 |
| 30 | Length rule + FUDGE + prefix | 34.2 | 0.71 | 0.90 | **0.85 [0.78–0.92]** | 25.0 |
| 60 | Fixed cut | 59.1 | 0.97 | 0.12 | 0.46 [0.36–0.56] | 20.6 |
| 60 | Length rule | 64.0 | 0.73 | **0.97** | 0.45 | 21.0 |
| 60 | Length rule + FUDGE + prefix | 63.9 | 0.75 | 0.89 | **0.86 [0.79–0.92]** | 24.8 |

- **The length rule hits the target and finishes the sentence.** Texts are on average 4 tokens longer than asked, 73–80% are within ±5 tokens, and 96–97% end with a full sentence, against about 10% for the fixed cut.
- **It costs almost nothing.** Perplexity rises by at most 2.5 points (at 15 tokens) and sentiment does not move (45–50% positive, like the cut).
- **The three constraints work together.** With FUDGE + prefix, 79–86% of texts are positive at every length, close to the 90% of the main run. They still end with a full sentence about 90% of the time. The small drop comes from the sentiment judge and the sentence-end bonus competing for the same tokens.

### CommonGen: lexical constraints, BLEU and ROUGE

CommonGen (Lin et al., 2020) gives 3–5 concepts (e.g. *cat, pet, couch*) and asks for one everyday sentence that uses all of them. The validation split has several human references per concept set, so the output can be scored with **BLEU-4** and **ROUGE-L**, and the constraint itself with **coverage** (the share of concepts used). First 200 validation concept sets, the same frozen GPT-2 small, top-k 10 (`python -m src.commongen`, `results/commongen.csv`).

Methods:
- **Zero-shot**: an instruction, then "Sentence:".
- **Few-shot**: three hand-written solved examples (none in the test set).
- **Few-shot + keyword boost λ**: at each step, every token that starts a missing concept gets +λ. This is a rule-based cousin of FUDGE (the "judge" checks whether a token starts a missing concept) and of PPLM's bag of words, at no extra cost.

| Method | BLEU-4 | ROUGE-L | Concept coverage | All concepts used | Empty output |
|---|---|---|---|---|---|
| Zero-shot | 0.4 | 20.4 | 0.40 | 0.31 | 27% |
| Few-shot | 3.3 | 31.1 | 0.42 | 0.08 | 0% |
| Few-shot + boost λ = 2 | 4.4 | 36.9 | 0.66 | 0.27 | 0% |
| **Few-shot + boost λ = 4** | **5.3** | **38.2** | **0.83** | **0.59** | 0% |

- **Decoding-time lexical control works.** The keyword boost doubles coverage (42% → 83%) and raises ROUGE-L by 7 points. The sentences become closer to the human ones, not just stuffed with keywords.
- **GPT-2 small is weak at this task.** BLEU-4 stays around 5, far from fine-tuned models, which reach about 25–30 in the CommonGen paper. Few-shot GPT-2 often copies the last example ("The band plays…").
- **Zero-shot coverage is misleading.** Many outputs just repeat the concept list ("climb, building, side.") and 27% are empty. This is the same lesson as the error analysis: always read the outputs behind a metric.


## Demo

**Live demo: https://controllable-text-generation.streamlit.app** (Streamlit Community Cloud, CPU only).

An interactive Streamlit page (`app.py`): type a prompt, pick a method and the controls, and see the generated text next to plain GPT-2 with the same seed.

```bash
pip install -r requirements.txt
streamlit run app.py          # then open http://localhost:8501
```

What the page offers:
- **Methods**: plain GPT-2, prompt prefix, FUDGE, FUDGE + prefix and PPLM (PPLM is the slow one on CPU: about 20 seconds for 20 tokens on a 4-core machine, against about 1 second for the others).
- **Controls**: sentiment (positive, negative or none), "also talk about food", λ for each FUDGE judge, the PPLM step size, the length and the seed.
- **Scores**: DistilBERT's P(positive) for each text (the independent judge used in the evaluation), and the FUDGE judges' P(positive) and P(food) after every token, which shows where the text turned. Food words are highlighted in the text.
- **Example prompts** to click, **input checks** (empty, too long, control characters) and an error message instead of a crash if a method fails.
- **Performance**: generation time and tokens per second for each run, and the size of every loaded model.

Everything runs on CPU with GPT-2 small. The trained weights are not in git; the app looks for them in `checkpoints/` (where `src/training.py` saves them) and, if they are missing, downloads them from `demo.weights_url` in `configs/config.yaml` (or from the folder in the `CTG_WEIGHTS_URL` environment variable). Methods whose weights cannot be found are greyed out; plain GPT-2 and the prompt prefix always work.

To publish the weights after training (GitHub release `judges-v1`, the default download folder):

```bash
gh release create judges-v1 checkpoints/fudge_judge.pt checkpoints/fudge_topic_judge.pt \
    checkpoints/pplm_discriminator.pt --title "Trained judges" --notes "Weights for the demo"
```

## Docker

```bash
docker build -t nlp-project .
docker run -p 8501:8501 nlp-project
```

Then open http://localhost:8501. The image uses the CPU build of PyTorch and already contains GPT-2 small and the DistilBERT judge, so it starts without downloading them. If `checkpoints/` holds trained weights at build time they are copied into the image; otherwise they are downloaded when the app starts. Two variants:

```bash
# use the weights on your machine without rebuilding
docker run -p 8501:8501 -v "$(pwd)/checkpoints:/app/checkpoints" nlp-project

# download the weights from another folder
docker run -p 8501:8501 -e CTG_WEIGHTS_URL=https://example.org/weights/ nlp-project
```

## Project Structure

```
controllable-text-generation/
├── data/
│   ├── raw/                # downloaded data (not committed)
│   ├── processed/          # cleaned data (not committed)
│   └── scripts/
│       └── download_data.py
├── models/
│   ├── baseline.py         # GPT-2 plain and prompt-prefix baselines
│   ├── advanced.py         # FUDGE judge and FUDGE decoding
│   ├── pplm.py             # PPLM discriminator and decoding
│   ├── length.py           # length as a third constraint
│   └── utils.py            # seeds, device, config loading
├── src/
│   ├── preprocessing.py
│   ├── training.py
│   ├── evaluation.py       # sentiment judge, control accuracy, distinct-n
│   ├── inference.py        # runs and scores the baselines
│   ├── experiments.py      # 200-text runs, ablations, error analysis
│   ├── length_experiment.py  # length control evaluation
│   ├── commongen.py        # CommonGen: BLEU-4, ROUGE-L, coverage
│   ├── human_eval.py       # blind human rating sheet and its analysis
│   └── demo_backend.py     # what app.py needs: weights, checks, generation, scores
├── notebooks/
│   ├── baselines.ipynb               # GPT-2 baselines, runs on Colab
│   ├── fudge.ipynb                   # FUDGE
│   ├── pplm_and_combinations.ipynb   # PPLM, FUDGE + prefix, positive + food
│   ├── exploration.ipynb             # Yelp data: label balance, lengths, food words
│   └── analysis.ipynb                # ablations, 200-text runs, error analysis
├── configs/
│   └── config.yaml         # all settings and seeds
├── tests/
│   └── test_model.py
├── report/                 # LaTeX source and figures of the report
├── report.pdf              # technical report
├── app.py                  # Streamlit demo
├── Dockerfile              # CPU image for the demo
├── requirements.txt
└── README.md
```

Run the tests with `pytest -q`.

## Future Work

Each item follows from a failure found in the error analysis:
- **Stop off-domain drift**, the main failure (65% of the sampled errors): always add a domain prefix such as "Restaurant review:", add a third FUDGE judge for "is a Yelp review", or fine-tune GPT-2 on Yelp.
- **Measure control better**: about 1 in 6 counted failures were metric mistakes. Use a Yelp-trained sentiment judge instead of SST-2, a topic classifier (or a larger food lexicon) instead of a 45-word list, and a small human check.
- **Fix PPLM's repetition** with a bag of words: a repetition penalty, a smaller step size for the bag-of-words loss, or switching that loss off once a food word has appeared.
- **Catch mixed reviews** that start positive and then turn: weight later tokens more, or sample several full continuations and re-rank them with the judges.
- **Try other methods from the literature** such as GeDi or DExperts, and a larger generator for CommonGen.
- **Human evaluation** of fluency and control on a small sample, to check the automatic metrics.

## Use of AI assistance

An AI coding assistant was used throughout this project: to write and debug much of the code, to run the experiments, to do the manual sort of the 153 failure texts in the error analysis, and to draft and edit this README and the report. I chose the project, reviewed the code and the results, and can explain every method, metric and design choice in it.

## References

- Radford et al. (2019). *Language Models are Unsupervised Multitask Learners* (GPT-2).
- Keskar et al. (2019). *CTRL: A Conditional Transformer Language Model for Controllable Generation*. arXiv:1909.05858.
- Dathathri et al. (2020). *Plug and Play Language Models: A Simple Approach to Controlled Text Generation*. ICLR.
- Yang & Klein (2021). *FUDGE: Controlled Text Generation With Future Discriminators*. NAACL.
- Krause et al. (2021). *GeDi: Generative Discriminator Guided Sequence Generation*. Findings of EMNLP.
- Liu et al. (2021). *DExperts: Decoding-Time Controlled Text Generation with Experts and Anti-Experts*. ACL.
- Li & Liang (2021). *Prefix-Tuning: Optimizing Continuous Prompts for Generation*. ACL.
- Holtzman et al. (2020). *The Curious Case of Neural Text Degeneration*. ICLR.
- Li et al. (2016). *A Diversity-Promoting Objective Function for Neural Conversation Models* (distinct-n). NAACL.
- Zhang, Zhao & LeCun (2015). *Character-level Convolutional Networks for Text Classification* (Yelp Polarity). NeurIPS.
- Dror et al. (2018). *The Hitchhiker's Guide to Testing Statistical Significance in Natural Language Processing*. ACL.

The full list (23 papers) is in the report.
