"""Score local tweet/rewrite pairs and export scores without the input text."""

import argparse
import csv
from pathlib import Path

from joblib import load
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

from train import read_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path, help="Private CSV with pair,tweet,ordinary columns")
    parser.add_argument("--training", type=Path, default=Path("data/raw/train.csv"))
    parser.add_argument("--model", type=Path, default=Path("results/tfidf_logistic.joblib"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()

    pairs = read_csv(args.pairs)
    ids = [row["pair"] for row in pairs]
    tweets = [row["tweet"].strip() for row in pairs]
    ordinary = [row["ordinary"].strip() for row in pairs]
    if not pairs or len(set(ids)) != len(pairs) or not all(ids + tweets + ordinary):
        parser.error("Provide unique pair IDs and two nonempty texts per pair")

    training = read_csv(args.training)
    training_text = [row["text"] for row in training]
    if {text.casefold().strip() for text in training_text} & {
        text.casefold() for text in tweets + ordinary
    }:
        parser.error("At least one pair text exactly matches a training example")

    naive_bayes = make_pipeline(
        CountVectorizer(ngram_range=(1, 2)), MultinomialNB(alpha=0.3)
    )
    naive_bayes.fit(training_text, [int(row["is_humor"]) for row in training])
    models = {
        "original_logistic": load(args.model),
        "tuned_naive_bayes": naive_bayes,
    }

    args.output.mkdir(parents=True, exist_ok=True)
    with (
        (args.output / "twitter-matched-pairs.csv").open("w", newline="") as detail_file,
        (args.output / "twitter-matched-summary.csv").open("w", newline="") as summary_file,
    ):
        detail = csv.writer(detail_file, lineterminator="\n")
        summary = csv.writer(summary_file, lineterminator="\n")
        detail.writerow(["pair", "model", "tweet_score", "ordinary_score", "tweet_ranked_higher",
                         "tweet_labeled_humorous", "ordinary_labeled_humorous"])
        summary.writerow(["model", "pairs", "tweet_ranked_higher", "ties",
                          "tweets_labeled_humorous", "ordinary_labeled_humorous"])
        for name, model in models.items():
            humor_index = list(model.classes_).index(1)
            tweet_scores = model.predict_proba(tweets)[:, humor_index]
            ordinary_scores = model.predict_proba(ordinary)[:, humor_index]
            for pair, tweet, plain in zip(ids, tweet_scores, ordinary_scores, strict=True):
                detail.writerow([pair, name, f"{tweet:.6f}", f"{plain:.6f}",
                                 tweet > plain, tweet > 0.5, plain > 0.5])
            summary.writerow([name, len(pairs), sum(tweet_scores > ordinary_scores),
                              sum(tweet_scores == ordinary_scores), sum(tweet_scores > 0.5),
                              sum(ordinary_scores > 0.5)])


if __name__ == "__main__":
    main()
