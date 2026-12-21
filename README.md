# Controllable Text Generation with Constraints

Steering GPT-2 toward a sentiment, topic and length with FUDGE and PPLM. NLP 2026 project (option 4).

> Status: week 2, FUDGE in place and compared with the baselines. Sections marked *TODO* are filled in as the project progresses.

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

*TODO: PPLM.*

## Training

```bash
python data/scripts/download_data.py --n 50000
python -m src.training --config configs/config.yaml   # saves checkpoints/fudge_judge.pt
```

Or run `notebooks/fudge.ipynb` on Colab (T4 GPU): the whole week 2 pipeline takes about 6 minutes.

## Evaluation

Run the baselines and print the metrics:

```bash
python -m src.inference --config configs/config.yaml           # baselines
python -m src.inference --config configs/config.yaml --fudge   # baselines + FUDGE + perplexity
```

Or open `notebooks/exploration.ipynb` in Google Colab.

Metrics:
- **Control accuracy**: share of generated texts that the sentiment judge labels with the target sentiment.
- **Distinct-1 / Distinct-2**: share of unique words / word pairs; low values mean repetitive text.
- **Perplexity**: median perplexity of the continuation under GPT-2 medium; lower = more fluent.

Results: 5 prompts × 10 seeds = 50 texts per method, target POSITIVE.

| Method | Control accuracy | Distinct-1 | Distinct-2 | Perplexity (median) |
|---|---|---|---|---|
| Plain GPT-2 | 0.62 | 0.414 | 0.881 | 16.6 |
| Prompt prefix ("Positive review: ") | **0.88** | 0.341 | 0.812 | **15.6** |
| FUDGE λ = 0 (judge off, top-k only) | 0.56 | 0.420 | 0.890 | 19.3 |
| FUDGE λ = 1 | 0.72 | **0.439** | 0.898 | 18.9 |
| FUDGE λ = 3 | 0.78 | 0.432 | **0.903** | 19.3 |
| FUDGE λ = 10 | 0.84 | 0.418 | 0.889 | 21.8 |

Findings so far:
- FUDGE works: the positive rate rises steadily with λ, from 56% (judge off) to 84%.
- It does not beat the prompt prefix on control (84% vs 88%). With 50 texts per method one text is 2 points, so the two are within noise.
- FUDGE keeps the text more varied than the prefix (distinct-2 0.89 vs 0.81), but fluency drops as λ grows (perplexity 19 → 22).
- The judge is the bottleneck: it is only 71% right after 5 tokens, so early steering is noisy.

Next: combine FUDGE with the prefix, and test a stronger judge.

## Demo

```bash
streamlit run app.py   # TODO
```

## Docker

```bash
docker build -t nlp-project .   # TODO
docker run -p 8501:8501 nlp-project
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
│   ├── advanced.py         # FUDGE and PPLM (to do)
│   └── utils.py            # seeds, device, config loading
├── src/
│   ├── preprocessing.py
│   ├── training.py
│   ├── evaluation.py       # sentiment judge, control accuracy, distinct-n
│   └── inference.py        # runs and scores the baselines
├── notebooks/
│   └── exploration.ipynb   # week 1 baselines, runs on Colab
├── configs/
│   └── config.yaml         # all settings and seeds
├── tests/
│   └── test_model.py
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
