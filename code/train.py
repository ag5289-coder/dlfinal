"""Train text-only baselines and evaluate on the supplied held-out split."""

import argparse
import csv
from pathlib import Path

from joblib import dump
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def check_ids(rows, name):
    ids = {row["id"] for row in rows}
    if "" in ids or len(ids) != len(rows):
        raise ValueError(f"{name} contains blank or duplicate IDs")
    return ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("test", type=Path)
    parser.add_argument("--test-labels", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()

    train = read_csv(args.train)
    test = read_csv(args.test)
    train_ids = check_ids(train, "Train split")
    test_ids = check_ids(test, "Test split")
    if train_ids & test_ids:
        raise ValueError("Train and test IDs overlap")
    if args.test_labels:
        labels = read_csv(args.test_labels)
        if check_ids(labels, "Test labels") != test_ids:
            raise ValueError("Test labels must match test text IDs")
        by_id = {row["id"]: row["is_humor"] for row in labels}
        for row in test:
            row["is_humor"] = by_id[row["id"]]

    train_text = [row["text"] for row in train]
    train_y = [int(row["is_humor"]) for row in train]
    test_text = [row["text"] for row in test]
    test_y = [int(row["is_humor"]) for row in test]

    models = {
        "majority": DummyClassifier(strategy="most_frequent"),
        "naive_bayes": make_pipeline(CountVectorizer(), MultinomialNB()),
        "tfidf_logistic": make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
            LogisticRegression(max_iter=1000, random_state=42),
        ),
    }

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "benchmark.csv").open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["model", "train_n", "test_n", "accuracy", "humor_f1", "macro_f1"])
        for name, model in models.items():
            model.fit(train_text, train_y)
            prediction = model.predict(test_text)
            accuracy = accuracy_score(test_y, prediction)
            humor_f1 = f1_score(test_y, prediction, zero_division=0)
            macro_f1 = f1_score(test_y, prediction, average="macro", zero_division=0)
            writer.writerow([name, len(train), len(test), accuracy, humor_f1, macro_f1])
            print(f"{name:16s} accuracy={accuracy:.3f} humor F1={humor_f1:.3f} macro F1={macro_f1:.3f}")

    dump(models["tfidf_logistic"], args.output / "tfidf_logistic.joblib")


if __name__ == "__main__":
    main()
