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

Our Naive Bayes result is close to the 0.884 F1 reported for the linear baseline in [Table 5 of the HaHackathon paper](https://aclanthology.org/2021.semeval-1.9.pdf). The baseline scores are in [results/benchmark.csv](results/benchmark.csv). The transformer scores are in [results/transformer_results](results/transformer_results/) and the extra analyses (predictions, confidence intervals, learning curve, rank sweep) are in [results/transformer_results_extended](results/transformer_results_extended/).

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

### Is the improvement real?

We bootstrapped the test set (2,000 resamples) and ran McNemar's exact test on the paired predictions (seed 0 shown; the other seeds agree).

| Comparison | Accuracy difference | 95% CI | p-value |
| --- | ---: | --- | ---: |
| Full fine-tuning vs Naive Bayes | +8.3 points | 6.1 to 10.7 | < 0.001 |
| LoRA vs Naive Bayes | +7.4 points | 5.2 to 9.7 | < 0.001 |
| Full fine-tuning vs TF-IDF logistic regression | +9.3 points | 7.0 to 11.7 | < 0.001 |
| Full fine-tuning vs LoRA | +0.9 points | −0.4 to 2.2 | 0.23 |

Full fine-tuning is right on 115 test examples where Naive Bayes is wrong, and wrong on 32 where Naive Bayes is right. The gap between full fine-tuning and LoRA is not statistically distinguishable (p between 0.13 and 0.28 across the three seeds).

### Learning curve

Test accuracy when training on a subset of the 8,000 training examples (2 seeds for the transformers below 8,000).

| Training examples | Full fine-tuning | LoRA | Naive Bayes | TF-IDF logistic |
| ---: | ---: | ---: | ---: | ---: |
| 250 | 0.820 | 0.839 | 0.761 | 0.713 |
| 500 | 0.847 | 0.856 | 0.786 | 0.757 |
| 1,000 | 0.868 | 0.877 | 0.812 | 0.777 |
| 2,000 | 0.895 | 0.884 | 0.809 | 0.807 |
| 8,000 | 0.923 | 0.914 | 0.840 | 0.830 |

DistilBERT trained on 250 examples scores about the same as or above the bag-of-words models trained on 2,000. The bag-of-words models level off, while the transformers keep improving. LoRA is level with or slightly ahead of full fine-tuning at small sizes. The differences of about one point are within test-set noise, so we don't claim more than that. See [the plot](results/transformer_results_extended/transformer_learning_curve.png).

### LoRA rank

We varied the LoRA rank with `lora_alpha = 4r`, one seed per rank.

| Rank r | Trainable parameters | Accuracy | Humor F1 |
| ---: | ---: | ---: | ---: |
| 1 | 610,562 | 0.892 | 0.911 |
| 2 | 628,994 | 0.904 | 0.920 |
| 4 | 665,858 | 0.903 | 0.920 |
| 8 | 739,586 | 0.914 | 0.930 |
| 16 | 887,042 | 0.911 | 0.927 |
| 32 | 1,181,954 | 0.918 | 0.933 |

Accuracy rises up to about r = 8 and then levels off. Most of the trainable parameters are the new classification head (about 590k), not the adapter. See [the plot](results/transformer_results_extended/transformer_rank_sweep.png).

### Did the learning rates matter?

We tried four learning rates for full fine-tuning and five for LoRA (2 seeds each) and chose each method's best by dev humor F1, not by test accuracy.

| Method | Learning rate | Dev humor F1 | Test accuracy |
| --- | ---: | ---: | ---: |
| Full | 1e-5 | 0.914 | 0.916 |
| Full | **2e-5** (default, chosen by dev) | 0.922 | 0.924 |
| Full | 5e-5 | 0.915 | 0.911 |
| Full | 1e-4 | 0.914 | 0.914 |
| LoRA | 5e-5 | 0.884 | 0.894 |
| LoRA | 1e-4 | 0.896 | 0.901 |
| LoRA | 2e-4 (default) | 0.904 | 0.915 |
| LoRA | 5e-4 | 0.913 | 0.913 |
| LoRA | **1e-3** (chosen by dev) | 0.913 | 0.913 |

Full fine-tuning is flat across the grid, and our default was already the best on dev. LoRA improves on dev at higher rates, but the dev-chosen rate gives the same test accuracy as the default (0.913 vs 0.915), and the dev scores at 5e-4 and 1e-3 are nearly equal. The gap between full fine-tuning and LoRA stays at about one point after tuning (+0.9 before, +1.1 after), so our result doesn't depend on the untuned learning rates. Files are in [results/transformer_results_extended2](results/transformer_results_extended2/).

### Where it still fails

[`transformer_confident_errors.csv`](results/transformer_results_extended/transformer_confident_errors.csv) lists the 50 test examples where the full model is most confidently wrong, next to the Naive Bayes score. Many of the confident false positives are casual, opinionated or social-media-style texts that annotators labeled non-humorous, and Naive Bayes makes most of the same mistakes. Some of the labels may be noisy. In our five joke/ordinary pairs (written by us as a demo, not an evaluation), the fine-tuned model separated the joke from the ordinary sentence well for two topics. It still scored the ordinary "coffee" and "phone" sentences above 0.9. See [the pair scores](results/transformer_results_extended/transformer_pilot_pairs.csv).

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
