"""Extra classical-baseline training: learning curve, 5-fold CV, wider dev-tuned sweep.

All model selection uses dev.csv (or inside CV folds) only. The test split is
scored once, for the single dev-selected configuration of the wider sweep.

Writes to results/analysis/:
  learning_curve_baselines.csv   test accuracy/F1 vs training size (5 random subsets each)
  cv_baselines.csv               5-fold stratified CV on train+dev (hyperparameters fixed from baselines_tuned.csv)
  wide_sweep_dev.csv             every config tried, with dev humor F1
  wide_sweep_selected.csv        the dev-selected config per family, scored once on test

Usage (from repo root):  python code/baseline_training_extra.py
"""

import ast
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

SEED = 42
RAW, RES = Path("data/raw"), Path("results")
OUT = RES / "analysis"


def make_nb(alpha, ngram):
    return make_pipeline(CountVectorizer(ngram_range=(1, ngram)), MultinomialNB(alpha=alpha))


def make_lr(C, ngram):
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, ngram), min_df=2, sublinear_tf=True),
        LogisticRegression(C=C, max_iter=2000, random_state=SEED),
    )


def scores(y, pred):
    return accuracy_score(y, pred), f1_score(y, pred, zero_division=0)


def learning_curve(tr, te, tuned):
    sizes = [500, 1000, 2000, 4000, len(tr)]
    rows = []
    for n in sizes:
        reps = 1 if n == len(tr) else 5
        for rep in range(reps):
            rng = np.random.default_rng(SEED + rep)
            # stratified subset keeps the 61/39 class mix stable across sizes
            idx = np.concatenate([
                rng.choice(np.where(tr["is_humor"] == c)[0], size=int(round(n * (tr["is_humor"] == c).mean())), replace=False)
                for c in (0, 1)
            ])
            sub = tr.iloc[idx]
            for name, model in (("naive_bayes_tuned", make_nb(**tuned["nb"])), ("tfidf_logistic_tuned", make_lr(**tuned["lr"]))):
                model.fit(sub["text"], sub["is_humor"])
                acc, f1 = scores(te["is_humor"], model.predict(te["text"]))
                rows.append({"model": name, "train_n": len(sub), "rep": rep, "accuracy": acc, "humor_f1": f1})
    df = pd.DataFrame(rows)
    summary = (df.groupby(["model", "train_n"])
               .agg(reps=("rep", "count"), acc_mean=("accuracy", "mean"), acc_min=("accuracy", "min"),
                    acc_max=("accuracy", "max"), f1_mean=("humor_f1", "mean"), f1_min=("humor_f1", "min"),
                    f1_max=("humor_f1", "max")).round(4).reset_index())
    summary.to_csv(OUT / "learning_curve_baselines.csv", index=False)
    print(summary.to_string(index=False))


def cv(tr, dv, tuned):
    full = pd.concat([tr, dv], ignore_index=True)
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    rows = []
    for fold, (a, b) in enumerate(skf.split(full["text"], full["is_humor"])):
        for name, make, params in (("naive_bayes_tuned", make_nb, tuned["nb"]), ("tfidf_logistic_tuned", make_lr, tuned["lr"])):
            m = make(**params).fit(full["text"].iloc[a], full["is_humor"].iloc[a])
            acc, f1 = scores(full["is_humor"].iloc[b], m.predict(full["text"].iloc[b]))
            rows.append({"model": name, "fold": fold, "accuracy": acc, "humor_f1": f1})
    df = pd.DataFrame(rows)
    s = df.groupby("model").agg(acc_mean=("accuracy", "mean"), acc_std=("accuracy", "std"), acc_min=("accuracy", "min"),
                                acc_max=("accuracy", "max"), f1_mean=("humor_f1", "mean")).round(4).reset_index()
    s["note"] = "hyperparameters fixed from the dev sweep, so slightly optimistic"
    s.to_csv(OUT / "cv_baselines.csv", index=False)
    print(s.to_string(index=False))


def wide_sweep(tr, dv, te):
    families = {
        "nb_word": (lambda alpha, ngram, min_df: make_pipeline(
            CountVectorizer(ngram_range=(1, ngram), min_df=min_df), MultinomialNB(alpha=alpha)),
            {"alpha": [0.1, 0.3, 0.5, 1.0], "ngram": [1, 2, 3], "min_df": [1, 2]}),
        "lr_word": (lambda C, ngram, min_df, cw: make_pipeline(
            TfidfVectorizer(ngram_range=(1, ngram), min_df=min_df, sublinear_tf=True),
            LogisticRegression(C=C, max_iter=3000, class_weight=cw, random_state=SEED)),
            {"C": [1, 3, 10, 30], "ngram": [1, 2], "min_df": [1, 2], "cw": [None, "balanced"]}),
        "lr_char": (lambda C, lo, hi: make_pipeline(
            TfidfVectorizer(analyzer="char_wb", ngram_range=(lo, hi), min_df=2, sublinear_tf=True),
            LogisticRegression(C=C, max_iter=3000, random_state=SEED)),
            {"C": [1, 3, 10], "lo": [2, 3], "hi": [4, 5]}),
        "svm_word": (lambda C, ngram: make_pipeline(
            TfidfVectorizer(ngram_range=(1, ngram), min_df=2, sublinear_tf=True),
            LinearSVC(C=C, random_state=SEED)),
            {"C": [0.1, 0.3, 1, 3], "ngram": [1, 2]}),
    }
    dev_rows, sel_rows = [], []
    for fam, (make, grid) in families.items():
        best = None
        for values in itertools.product(*grid.values()):
            params = dict(zip(grid.keys(), values))
            m = make(**params).fit(tr["text"], tr["is_humor"])
            acc, f1 = scores(dv["is_humor"], m.predict(dv["text"]))
            dev_rows.append({"family": fam, "params": str(params), "dev_accuracy": round(acc, 4), "dev_humor_f1": round(f1, 4)})
            if best is None or f1 > best[0]:
                best = (f1, params)
        m = make(**best[1]).fit(tr["text"], tr["is_humor"])  # test scored once per family
        acc, f1 = scores(te["is_humor"], m.predict(te["text"]))
        sel_rows.append({"family": fam, "dev_selected_params": str(best[1]), "dev_humor_f1": round(best[0], 4),
                         "test_accuracy": round(acc, 4), "test_humor_f1": round(f1, 4)})
        print(f"{fam:10s} dev F1={best[0]:.4f}  test acc={acc:.3f} F1={f1:.3f}  {best[1]}")
    pd.DataFrame(dev_rows).to_csv(OUT / "wide_sweep_dev.csv", index=False)
    pd.DataFrame(sel_rows).to_csv(OUT / "wide_sweep_selected.csv", index=False)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tr, dv, te = (pd.read_csv(RAW / f"{n}.csv") for n in ("train", "dev", "test"))
    p = pd.read_csv(RES / "baselines_tuned.csv").set_index("model")["params"]
    tuned = {"nb": ast.literal_eval(p["naive_bayes_dev_tuned"]), "lr": ast.literal_eval(p["tfidf_logistic_dev_tuned"])}
    print("== learning curve"); learning_curve(tr, te, tuned)
    print("== 5-fold CV on train+dev"); cv(tr, dv, tuned)
    print("== wide sweep (dev-selected, test scored once)"); wide_sweep(tr, dv, te)


if __name__ == "__main__":
    main()
