# Can a model tell a joke from an ordinary sentence?

We trained two classical models and fine-tuned a small transformer to predict whether a short text is humorous. Our follow-up question is whether the models can tell a joke apart from an ordinary sentence about the same topic. One example from our notebook is “The grocery store closes at nine.” The logistic regression model gave it a humor score of 0.647, above its 0.5 cutoff.

## Data and results

We used HaHackathon Task 1a, which has human humor labels. We trained on 8,000 examples and evaluated on the official 1,000-example test split. We used only the text as input.

| Model | Accuracy | Humor F1 |
| --- | ---: | ---: |
| Always predicts humorous | 61.5% | 0.762 |
| Bag-of-words Naive Bayes | 84.0% | 0.872 |
| TF-IDF logistic regression | 83.0% | 0.865 |
| DistilBERT, full fine-tuning (mean of 3 seeds) | 92.3% | 0.938 |
| DistilBERT, LoRA r=8 (mean of 3 seeds) | 91.4% | 0.930 |

Our Naive Bayes result is close to the 0.884 F1 reported for the linear baseline in [Table 5 of the HaHackathon paper](https://aclanthology.org/2021.semeval-1.9.pdf). The baseline scores are in [results/benchmark.csv](results/benchmark.csv). The transformer scores are in [results/transformer_results](results/transformer_results/).

## Fine-tuning a small transformer

We fine-tuned `distilbert-base-uncased` (67M parameters) in two ways, as taught in the course: full fine-tuning, which updates every weight, and LoRA, which freezes the model and trains small low-rank matrices on the attention query and value layers (`r=8`, `lora_alpha=32`, `lora_dropout=0.05`) plus the classification head. Both use 3 epochs, batch size 32, and the official `dev.csv` to pick the best epoch. The test set is scored once per run. We ran 3 seeds per method.

| | Full fine-tuning | LoRA |
| --- | ---: | ---: |
| Trainable parameters | 66,955,010 | 739,586 (1.1%) |
| Saved model size | 267.8 MB | 3.0 MB |
| Training time per run | about 66 s | about 34 s |

- Fine-tuning beats the best bag-of-words model by about 8 accuracy points and 6.6 humor-F1 points. That is much larger than the spread across seeds (0.0003 humor F1 for full fine-tuning, 0.002 for LoRA).
- LoRA comes within about 1 point of full fine-tuning while training 1.1% of the parameters. With 1,000 test examples, the sampling noise is also about 1 point, so we don't read the gap between the two as a real difference.
- We did not tune learning rates or epochs. The results are for one dataset of short, crowd-labeled texts.

The notebook is [code/finetune_transformer.ipynb](code/finetune_transformer.ipynb). It is written for Google Colab with a GPU. Upload `train.csv`, `dev.csv` and `test.csv` from `data/raw/` when it asks.

## Five-pair pilot

We paired five jokes we had already picked with ordinary sentences about the same topics. The logistic regression model scored the joke higher in all five pairs. At its 0.5 cutoff, it still labeled two of the ordinary sentences as humorous.

The [pilot scores](results/paired-pilot.csv) cover five handpicked jokes, so they show how the model handled this batch. We didn't collect independent reader ratings.

## Run the project

Download the official dataset using the [data instructions](data/README.md). Then run these commands from the repository root.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python code/train.py data/raw/train.csv data/raw/test.csv
```

The training script writes the benchmark scores and saves the logistic regression model to `results/tfidf_logistic.joblib`.

To try the model yourself, open [Humor Model.ipynb](Humor%20Model.ipynb) in Jupyter using the project Python environment. Run the first code cell to load the model. Under “Try a few lines,” paste one joke or sentence per line and run the cell. The notebook prints each line and its score.

`code/pilot.py` is a separate demo that makes a blind A/B ballot from a batch of five jokes. To try it, run:

```sh
.venv/bin/python code/pilot.py data/demo-jokes.csv --output results/demo --seed 7
```

This project was built for Applied Deep Learning and AI at Columbia University.
