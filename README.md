# Can a model tell a joke from an ordinary sentence?

We trained two models to predict whether a short text is humorous. Our follow-up question is whether the models can tell a joke apart from an ordinary sentence about the same topic. One example from our notebook is “The grocery store closes at nine.” The logistic regression model gave it a humor score of 0.647, above its 0.5 cutoff.

## Data and results

We used HaHackathon Task 1a, which has human humor labels. We trained on 8,000 examples and evaluated on the official 1,000-example test split. We used only the text as input.

| Model | Accuracy | Humor F1 |
| --- | ---: | ---: |
| Always predicts humorous | 61.5% | 0.762 |
| Bag-of-words Naive Bayes | 84.0% | 0.872 |
| TF-IDF logistic regression | 83.0% | 0.865 |

Our Naive Bayes result is close to the 0.884 F1 reported for the linear baseline in [Table 5 of the HaHackathon paper](https://aclanthology.org/2021.semeval-1.9.pdf). The full scores are in [results/benchmark.csv](results/benchmark.csv).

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
