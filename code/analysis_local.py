"""Local analyses on saved predictions and the baselines (no GPU needed).

Reads:  data/raw/*.csv, results/baselines_tuned.csv,
        results/baseline_predictions.csv,
        results/transformer_results_extended2/transformer_predictions.csv
Writes: results/analysis/*.csv

Analyses
  1. paired_vs_tuned_nb   DistilBERT vs the dev-tuned Naive Bayes (exact McNemar + bootstrap CI)
  2. error_by_group       accuracy by humor_rating / controversy / offense bin
  3. offense_corr         does the humor score track offense_rating?
  4. top_ngrams           what the linear baselines key on
  5. corruption           baselines re-scored on shuffled / truncated / stripped text
  6. topic_pairs          pairwise ranking on automatically topic-matched joke / non-joke pairs

Usage (from repo root):  python code/analysis_local.py
"""

import ast
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, spearmanr
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

SEED = 42
RAW = Path("data/raw")
RES = Path("results")
OUT = RES / "analysis"
TRANS = RES / "transformer_results_extended2" / "transformer_predictions.csv"


def load():
    tr, dv, te = (pd.read_csv(RAW / f"{n}.csv") for n in ("train", "dev", "test"))
    base = pd.read_csv(RES / "baseline_predictions.csv").set_index("id")
    trans = pd.read_csv(TRANS).set_index("id")
    te = te.set_index("id", drop=False)
    assert set(te.index) == set(base.index) == set(trans.index), "id mismatch across files"
    base, trans = base.loc[te.index], trans.loc[te.index]
    params = pd.read_csv(RES / "baselines_tuned.csv").set_index("model")["params"]
    tuned = {k: ast.literal_eval(params[k]) for k in ("naive_bayes_dev_tuned", "tfidf_logistic_dev_tuned")}
    return tr, dv, te, base, trans, tuned


def build_models(tr, tuned):
    p_nb, p_lr = tuned["naive_bayes_dev_tuned"], tuned["tfidf_logistic_dev_tuned"]
    nb = make_pipeline(CountVectorizer(ngram_range=(1, p_nb["ngram"])), MultinomialNB(alpha=p_nb["alpha"]))
    lr = make_pipeline(
        TfidfVectorizer(ngram_range=(1, p_lr["ngram"]), min_df=2, sublinear_tf=True),
        LogisticRegression(C=p_lr["C"], max_iter=2000, random_state=SEED),
    )
    for m in (nb, lr):
        m.fit(tr["text"], tr["is_humor"])
    return {"naive_bayes_dev_tuned": nb, "tfidf_logistic_dev_tuned": lr}


def score_table(te, base, trans):
    """One DataFrame of test probabilities for every model (same index as te)."""
    p = pd.DataFrame(index=te.index)
    p["naive_bayes_dev_tuned"] = base["naive_bayes_dev_tuned_prob"]
    p["tfidf_logistic_dev_tuned"] = base["tfidf_logistic_dev_tuned_prob"]
    p["length_only"] = base["length_only_prob"]
    p["distilbert_full_seed0"] = trans["p_full_seed0"]
    p["distilbert_full_mean3"] = trans[["p_full_seed0", "p_full_seed1", "p_full_seed2"]].mean(axis=1)
    p["distilbert_lora_seed0"] = trans["p_lora_seed0"]
    p["distilbert_lora_mean3"] = trans[["p_lora_seed0", "p_lora_seed1", "p_lora_seed2"]].mean(axis=1)
    return p


def mcnemar_exact(y, a_pred, b_pred):
    a_ok, b_ok = a_pred == y, b_pred == y
    only_a, only_b = int((a_ok & ~b_ok).sum()), int((~a_ok & b_ok).sum())
    n = only_a + only_b
    p = binomtest(only_a, n, 0.5).pvalue if n else 1.0
    return only_a, only_b, p


def boot_diff(y, a_pred, b_pred, n=5000, seed=SEED):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), size=(n, len(y)))
    d = np.array([(a_pred[i] == y[i]).mean() - (b_pred[i] == y[i]).mean() for i in idx])
    return np.percentile(d, 2.5), np.percentile(d, 97.5)


def paired_vs_tuned_nb(te, probs):
    y = te["is_humor"].to_numpy()
    ref = (probs["naive_bayes_dev_tuned"] >= 0.5).astype(int).to_numpy()
    rows = []
    for name in ("distilbert_full_mean3", "distilbert_lora_mean3", "distilbert_full_seed0", "distilbert_lora_seed0"):
        pred = (probs[name] >= 0.5).astype(int).to_numpy()
        oa, ob, p = mcnemar_exact(y, pred, ref)
        lo, hi = boot_diff(y, pred, ref)
        rows.append({
            "A": name, "B": "naive_bayes_dev_tuned",
            "acc_A": (pred == y).mean(), "acc_B": (ref == y).mean(),
            "diff": (pred == y).mean() - (ref == y).mean(), "diff_ci_lo": lo, "diff_ci_hi": hi,
            "only_A_right": oa, "only_B_right": ob, "mcnemar_exact_p": p,
        })
    # full vs LoRA, using the 3-seed mean probabilities
    a = (probs["distilbert_full_mean3"] >= 0.5).astype(int).to_numpy()
    b = (probs["distilbert_lora_mean3"] >= 0.5).astype(int).to_numpy()
    oa, ob, p = mcnemar_exact(y, a, b)
    lo, hi = boot_diff(y, a, b)
    rows.append({"A": "distilbert_full_mean3", "B": "distilbert_lora_mean3",
                 "acc_A": (a == y).mean(), "acc_B": (b == y).mean(), "diff": (a == y).mean() - (b == y).mean(),
                 "diff_ci_lo": lo, "diff_ci_hi": hi, "only_A_right": oa, "only_B_right": ob, "mcnemar_exact_p": p})
    pd.DataFrame(rows).round(4).to_csv(OUT / "paired_vs_tuned_nb.csv", index=False)


def error_by_group(te, probs):
    y = te["is_humor"].to_numpy()
    groups = {}
    h = te["humor_rating"]
    groups["humor items: rating <1.5"] = (y == 1) & (h < 1.5)
    groups["humor items: rating 1.5-2.0"] = (y == 1) & (h >= 1.5) & (h < 2.0)
    groups["humor items: rating 2.0-2.5"] = (y == 1) & (h >= 2.0) & (h < 2.5)
    groups["humor items: rating >=2.5"] = (y == 1) & (h >= 2.5)
    groups["humor items: not controversial"] = (y == 1) & (te["humor_controversy"] == 0)
    groups["humor items: controversial"] = (y == 1) & (te["humor_controversy"] == 1)
    groups["non-humor items (all)"] = y == 0
    groups["offense rating >=1.5 (all)"] = (te["offense_rating"] >= 1.5).to_numpy()
    groups["offense rating <1.5 (all)"] = (te["offense_rating"] < 1.5).to_numpy()
    rows = []
    for g, mask in groups.items():
        mask = np.asarray(mask)
        row = {"group": g, "n": int(mask.sum())}
        for m in probs.columns:
            pred = (probs[m] >= 0.5).astype(int).to_numpy()
            row[m] = round(float((pred[mask] == y[mask]).mean()), 3) if mask.any() else np.nan
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "error_by_group.csv", index=False)


def offense_corr(te, probs):
    rows = []
    y = te["is_humor"].to_numpy()
    for m in probs.columns:
        for label, mask in (("all", np.ones(len(y), bool)), ("humor only", y == 1), ("non-humor only", y == 0)):
            rho, p = spearmanr(probs[m].to_numpy()[mask], te["offense_rating"].to_numpy()[mask])
            rows.append({"model": m, "subset": label, "n": int(mask.sum()), "spearman_rho": round(rho, 3), "p": p})
    # same, but humor_rating (only defined for humorous items)
    hm = y == 1
    for m in probs.columns:
        rho, p = spearmanr(probs[m].to_numpy()[hm], te["humor_rating"].to_numpy()[hm])
        rows.append({"model": m, "subset": "humor only, vs humor_rating", "n": int(hm.sum()),
                     "spearman_rho": round(rho, 3), "p": p})
    pd.DataFrame(rows).to_csv(OUT / "offense_corr.csv", index=False)


def top_ngrams(models, k=25):
    rows = []
    lr = models["tfidf_logistic_dev_tuned"]
    names = np.array(lr[0].get_feature_names_out())
    coef = lr[-1].coef_[0]
    order = np.argsort(coef)
    for rank, i in enumerate(order[::-1][:k], 1):
        rows.append({"model": "logreg", "direction": "humor", "rank": rank, "ngram": names[i], "weight": round(coef[i], 3)})
    for rank, i in enumerate(order[:k], 1):
        rows.append({"model": "logreg", "direction": "non-humor", "rank": rank, "ngram": names[i], "weight": round(coef[i], 3)})
    nb = models["naive_bayes_dev_tuned"]
    names = np.array(nb[0].get_feature_names_out())
    lp = nb[-1].feature_log_prob_
    ratio = lp[1] - lp[0]
    counts = np.asarray(nb[-1].feature_count_).sum(axis=0)
    ok = counts >= 5  # ignore very rare n-grams
    order = np.argsort(np.where(ok, ratio, 0))
    for rank, i in enumerate(order[::-1][:k], 1):
        rows.append({"model": "naive_bayes", "direction": "humor", "rank": rank, "ngram": names[i], "weight": round(ratio[i], 3)})
    for rank, i in enumerate(order[:k], 1):
        rows.append({"model": "naive_bayes", "direction": "non-humor", "rank": rank, "ngram": names[i], "weight": round(ratio[i], 3)})
    pd.DataFrame(rows).to_csv(OUT / "top_ngrams.csv", index=False)


def corrupt(texts, kind, rng):
    out = []
    for t in texts:
        words = t.split()
        if kind == "original":
            out.append(t)
        elif kind == "shuffle_words":
            w = words[:]
            rng.shuffle(w)
            out.append(" ".join(w))
        elif kind == "first_half":
            out.append(" ".join(words[: max(1, len(words) // 2)]))
        elif kind == "last_half":
            out.append(" ".join(words[len(words) // 2:]))
        elif kind == "strip_punct":
            out.append(re.sub(r"[^\w\s]", "", t))
        else:
            raise ValueError(kind)
    return out


def corruption(te, models):
    y = te["is_humor"].to_numpy()
    rows = []
    for kind in ("original", "shuffle_words", "first_half", "last_half", "strip_punct"):
        rng = np.random.default_rng(SEED)
        texts = corrupt(te["text"].tolist(), kind, rng)
        for name, m in models.items():
            pred = m.predict(texts)
            rows.append({"model": name, "corruption": kind, "accuracy": round(accuracy_score(y, pred), 3),
                         "humor_f1": round(f1_score(y, pred, zero_division=0), 3)})
    pd.DataFrame(rows).to_csv(OUT / "corruption_baselines.csv", index=False)


def topic_pairs(te, probs):
    """Pair every humorous test item with its nearest non-humorous test item (TF-IDF cosine)."""
    y = te["is_humor"].to_numpy()
    vec = TfidfVectorizer(stop_words="english", sublinear_tf=True)
    X = vec.fit_transform(te["text"])
    hi, ni = np.where(y == 1)[0], np.where(y == 0)[0]
    sim = (X[hi] @ X[ni].T).toarray()
    nearest = sim.argmax(axis=1)
    pairs = pd.DataFrame({
        "joke_id": te.index[hi], "ordinary_id": te.index[ni[nearest]], "similarity": sim.max(axis=1),
        "joke_text": te["text"].to_numpy()[hi], "ordinary_text": te["text"].to_numpy()[ni[nearest]],
    })
    ln_j = pairs["joke_text"].str.len().to_numpy()
    ln_o = pairs["ordinary_text"].str.len().to_numpy()
    pairs["length_ratio_diff"] = np.abs(ln_j - ln_o) / np.maximum(ln_j, ln_o)
    pairs.to_csv(OUT / "topic_pairs.csv", index=False)

    subsets = {
        "all pairs": np.ones(len(pairs), bool),
        "top half by similarity": (pairs["similarity"] >= pairs["similarity"].median()).to_numpy(),
        "length-matched (<30% diff)": (pairs["length_ratio_diff"] < 0.3).to_numpy(),
        "similar AND length-matched": ((pairs["similarity"] >= pairs["similarity"].median()) & (pairs["length_ratio_diff"] < 0.3)).to_numpy(),
    }
    rows = []
    for m in probs.columns:
        pj = probs.loc[pairs["joke_id"], m].to_numpy()
        po = probs.loc[pairs["ordinary_id"], m].to_numpy()
        win = (pj > po) + 0.5 * (pj == po)
        for label, mask in subsets.items():
            rows.append({"model": m, "subset": label, "n_pairs": int(mask.sum()),
                         "pairwise_acc": round(float(win[mask].mean()), 3)})
    pd.DataFrame(rows).to_csv(OUT / "topic_pairs_ranking.csv", index=False)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tr, dv, te, base, trans, tuned = load()
    models = build_models(tr, tuned)
    probs = score_table(te, base, trans)
    paired_vs_tuned_nb(te, probs)
    error_by_group(te, probs)
    offense_corr(te, probs)
    top_ngrams(models)
    corruption(te, models)
    topic_pairs(te, probs)
    print("wrote", sorted(p.name for p in OUT.glob("*.csv")))


if __name__ == "__main__":
    main()
