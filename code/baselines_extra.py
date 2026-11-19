"""Extra baseline checks: length-only baseline, dev-tuned NB/LR, bootstrap CIs.

Hyperparameters are chosen on dev.csv only. The test split is scored once per
final configuration. Saves per-example test predictions so paired tests
(McNemar) and error analysis can be run later.

Usage (from repo root):
    python code/baselines_extra.py data/raw/train.csv data/raw/dev.csv data/raw/test.csv
"""

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

SEED = 42


def length_features(texts):
    return np.array([[len(t), len(t.split())] for t in texts], dtype=float)


def metrics(y, pred):
    return accuracy_score(y, pred), f1_score(y, pred, zero_division=0)


def bootstrap_ci(y, pred, n=2000, seed=SEED):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), size=(n, len(y)))
    acc = np.array([accuracy_score(y[i], pred[i]) for i in idx])
    f1 = np.array([f1_score(y[i], pred[i], zero_division=0) for i in idx])
    q = lambda a: (np.percentile(a, 2.5), np.percentile(a, 97.5))
    return q(acc), q(f1)


def tune(make, grid, tr_x, tr_y, dev_x, dev_y):
    """Return (best_params, dev_f1_by_params). Selection uses dev humor F1 only."""
    scores = {}
    for values in itertools.product(*grid.values()):
        params = dict(zip(grid.keys(), values))
        model = make(**params).fit(tr_x, tr_y)
        scores[tuple(values)] = f1_score(dev_y, model.predict(dev_x), zero_division=0)
    best = max(scores, key=scores.get)
    return dict(zip(grid.keys(), best)), scores[best]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("train", type=Path)
    ap.add_argument("dev", type=Path)
    ap.add_argument("test", type=Path)
    ap.add_argument("--output", type=Path, default=Path("results"))
    a = ap.parse_args()

    tr, dv, te = (pd.read_csv(p) for p in (a.train, a.dev, a.test))
    for name, df in (("train", tr), ("dev", dv), ("test", te)):
        if df["id"].duplicated().any():
            raise ValueError(f"{name} has duplicate IDs")
    if set(tr["id"]) & set(te["id"]) or set(dv["id"]) & set(te["id"]) or set(tr["id"]) & set(dv["id"]):
        raise ValueError("Splits overlap")

    trx, try_ = tr["text"].tolist(), tr["is_humor"].to_numpy()
    dvx, dvy = dv["text"].tolist(), dv["is_humor"].to_numpy()
    tex, tey = te["text"].tolist(), te["is_humor"].to_numpy()

    def nb(alpha, ngram):
        return make_pipeline(CountVectorizer(ngram_range=(1, ngram)), MultinomialNB(alpha=alpha))

    def lr(C, ngram):
        return make_pipeline(
            TfidfVectorizer(ngram_range=(1, ngram), min_df=2, sublinear_tf=True),
            LogisticRegression(C=C, max_iter=2000, random_state=SEED),
        )

    configs = {}
    nb_params, nb_dev = tune(nb, {"alpha": [0.1, 0.3, 0.5, 1.0, 2.0], "ngram": [1, 2]}, trx, try_, dvx, dvy)
    lr_params, lr_dev = tune(lr, {"C": [0.3, 1, 3, 10, 30], "ngram": [1, 2]}, trx, try_, dvx, dvy)
    configs["naive_bayes_dev_tuned"] = (nb(**nb_params), trx, tex, nb_params, nb_dev)
    configs["tfidf_logistic_dev_tuned"] = (lr(**lr_params), trx, tex, lr_params, lr_dev)

    # Length-only baseline: can character/word count alone separate jokes from non-jokes?
    len_model = LogisticRegression(max_iter=1000, random_state=SEED)
    len_model.fit(length_features(trx), try_)
    len_dev = f1_score(dvy, len_model.predict(length_features(dvx)), zero_division=0)

    rows, preds = [], pd.DataFrame({"id": te["id"], "is_humor": tey})

    def record(name, params, dev_f1, pred, prob):
        acc, f1 = metrics(tey, pred)
        (alo, ahi), (flo, fhi) = bootstrap_ci(tey, pred)
        rows.append({
            "model": name, "params": params, "dev_humor_f1": round(dev_f1, 4),
            "test_accuracy": round(acc, 4), "acc_ci_lo": round(alo, 4), "acc_ci_hi": round(ahi, 4),
            "test_humor_f1": round(f1, 4), "f1_ci_lo": round(flo, 4), "f1_ci_hi": round(fhi, 4),
        })
        preds[f"{name}_pred"] = pred
        preds[f"{name}_prob"] = prob
        print(f"{name:28s} acc={acc:.3f} [{alo:.3f},{ahi:.3f}]  F1={f1:.3f} [{flo:.3f},{fhi:.3f}]  {params}")

    for name, (model, fit_x, test_x, params, dev_f1) in configs.items():
        model.fit(fit_x, try_)
        record(name, params, dev_f1, model.predict(test_x), model.predict_proba(test_x)[:, 1])
    record("length_only", "chars+words", len_dev,
           len_model.predict(length_features(tex)), len_model.predict_proba(length_features(tex))[:, 1])
    maj = np.full(len(tey), int(np.bincount(try_).argmax()))
    record("majority", "-", f1_score(dvy, np.full(len(dvy), maj[0]), zero_division=0), maj, maj.astype(float))

    a.output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(a.output / "baselines_tuned.csv", index=False)
    preds.to_csv(a.output / "baseline_predictions.csv", index=False)


if __name__ == "__main__":
    main()
