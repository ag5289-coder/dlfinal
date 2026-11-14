"""Create a blind A/B ballot from batches of five jokes per prompt."""

import argparse
import csv
import random
from pathlib import Path

from joblib import load

from train import read_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidates", type=Path, help="CSV with prompt and joke columns")
    parser.add_argument("--model", type=Path, default=Path("results/tfidf_logistic.joblib"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    batches = {}
    for row in read_csv(args.candidates):
        prompt, joke = row["prompt"].strip(), row["joke"].strip()
        if not prompt or not joke:
            parser.error("Each row needs a nonempty prompt and joke")
        batches.setdefault(prompt, []).append(joke)
    if not batches or any(len(jokes) != 5 or len(set(jokes)) != 5 for jokes in batches.values()):
        parser.error("Supply exactly five distinct jokes for each prompt")

    model = load(args.model)
    humor_index = list(model.classes_).index(1)
    rng = random.Random(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    with (
        (args.output / "pilot-ballot.csv").open("w", newline="", encoding="utf-8") as ballot,
        (args.output / "pilot-key.csv").open("w", newline="", encoding="utf-8") as key,
    ):
        ballot_writer, key_writer = csv.writer(ballot, lineterminator="\n"), csv.writer(key, lineterminator="\n")
        ballot_writer.writerow(["pair_id", "prompt", "joke_a", "joke_b", "vote"])
        key_writer.writerow(["pair_id", "model_choice", "random_choice"])
        for pair_id, (prompt, jokes) in enumerate(batches.items(), start=1):
            scores = model.predict_proba(jokes)[:, humor_index]
            top = int(scores.argmax())
            random_pick = rng.randrange(len(jokes))
            if top == random_pick:
                key_writer.writerow([pair_id, "tie", "tie"])
                continue
            choices = [top, random_pick]
            rng.shuffle(choices)
            ballot_writer.writerow([pair_id, prompt, jokes[choices[0]], jokes[choices[1]], ""])
            key_writer.writerow([pair_id, "AB"[choices.index(top)], "AB"[choices.index(random_pick)]])


if __name__ == "__main__":
    main()
