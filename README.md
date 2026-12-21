# Controllable Text Generation with Constraints

Steering GPT-2 toward a sentiment, topic and length with FUDGE and PPLM. NLP 2026 project (option 4).

> Status: week 1, baselines in place. Sections marked *TODO* are filled in as the project progresses.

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

*TODO: FUDGE and PPLM classifiers, hyperparameter tuning.*

## Training

```bash
python -m src.training --config configs/config.yaml   # TODO (week 2)
```

## Evaluation

Run the baselines and print the metrics:

```bash
python -m src.inference --config configs/config.yaml
```

Or open `notebooks/exploration.ipynb` in Google Colab.

Metrics:
- **Control accuracy**: share of generated texts that the sentiment judge labels with the target sentiment.
- **Distinct-1 / Distinct-2**: share of unique words / word pairs; low values mean repetitive text.
- *TODO: perplexity (fluency).*

| Method | Control accuracy | Distinct-1 | Distinct-2 |
|---|---|---|---|
| Plain GPT-2 | *TODO* | | |
| Prompt prefix | *TODO* | | |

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
