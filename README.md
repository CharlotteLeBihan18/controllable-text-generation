# Controllable Text Generation with Constraints

Steering GPT-2 toward a sentiment, topic and length with FUDGE and PPLM. NLP 2026 project (option 4).

> Status: FUDGE, PPLM, FUDGE + prefix and a positive + food control are in place, all compared with the baselines. Sections marked *TODO* are filled in as the project progresses.

## Overview

Language models such as GPT-2 write fluent text but offer no direct way to choose *what kind* of text they write: positive or negative, about a given topic, of a given length. This project studies **controllable generation**: steering a frozen GPT-2 at decoding time, without retraining it.

Approach:
1. **Baselines**: plain GPT-2, and GPT-2 with a prompt prefix ("Positive review: ").
2. **FUDGE** (Yang & Klein, 2021): a small classifier re-weights GPT-2's next-token probabilities.
3. **PPLM** (Dathathri et al., 2020): gradients from an attribute classifier shift GPT-2's hidden states.

Each method is evaluated on the trade-off between **control** (did we get the attribute?) and **quality** (is the text fluent and non-repetitive?).

*TODO: expand to 3-4 paragraphs.*

## Installation

Prerequisites:
- Python 3.8+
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

*TODO: statistics and preprocessing steps.*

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

Next: tune λ for each judge, a larger run (100+ texts per method), and the error analysis.

## Demo

An interactive Streamlit page (`app.py`): type a prompt, pick a method and the controls, and see the generated text next to plain GPT-2 with the same seed.

```bash
pip install -r requirements.txt
streamlit run app.py          # then open http://localhost:8501
```

What the page offers:
- **Methods**: plain GPT-2, prompt prefix, FUDGE, FUDGE + prefix and PPLM (PPLM can take a minute or more on CPU, so it defaults to 20 tokens).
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
│   └── utils.py            # seeds, device, config loading
├── src/
│   ├── preprocessing.py
│   ├── training.py
│   ├── evaluation.py       # sentiment judge, control accuracy, distinct-n
│   ├── inference.py        # runs and scores the baselines
│   └── demo_backend.py     # what app.py needs: weights, checks, generation, scores
├── notebooks/
│   ├── baselines.ipynb               # GPT-2 baselines, runs on Colab
│   ├── fudge.ipynb                   # FUDGE
│   ├── pplm_and_combinations.ipynb   # PPLM, FUDGE + prefix, positive + food
│   └── experiments.ipynb             # ablations, 200-text runs, error analysis
├── configs/
│   └── config.yaml         # all settings and seeds
├── tests/
│   └── test_model.py
├── app.py                  # Streamlit demo
├── Dockerfile              # CPU image for the demo
├── requirements.txt
└── README.md
```

Run the tests with `pytest -q`.

## Future Work

*TODO*

## References

- Radford et al. (2019). *Language Models are Unsupervised Multitask Learners* (GPT-2).
- Yang & Klein (2021). *FUDGE: Controlled Text Generation With Future Discriminators*. NAACL.
- Dathathri et al. (2020). *Plug and Play Language Models: A Simple Approach to Controlled Text Generation*. ICLR.
- Li et al. (2016). *A Diversity-Promoting Objective Function for Neural Conversation Models* (distinct-n). NAACL.
