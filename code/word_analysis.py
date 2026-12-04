"""Flag words, accuracy by text length, and tricky sentences (baselines; DistilBERT scores come from saved predictions).

Flag words are chosen from the TRAINING set only (smoothed log-odds, document frequency >= 25).
Their behavior is then checked on the held-out test set.

Reads:  data/raw/*.csv, data/tricky-sentences.csv, results/baselines_tuned.csv,
        results/baseline_predictions.csv, results/transformer_results_extended2/transformer_predictions.csv
Writes: results/analysis/flag_words.csv, flag_word_examples.csv, accuracy_by_length.csv,
        flag_words_by_length.csv, tricky_scores_baselines.csv, edit_flip_baselines.csv

Usage (from repo root):  python code/word_analysis.py
"""

import ast
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

SEED, RAW, RES = 42, Path("data/raw"), Path("results")
OUT = RES / "analysis"
MIN_DF, TOP_K = 25, 30
TOK = re.compile(r"[a-z']+")


def words_of(t):
    return set(TOK.findall(t.lower()))


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tr, dv, te = (pd.read_csv(RAW / f"{n}.csv", encoding="utf-8-sig") for n in ("train", "dev", "test"))
    for d in (tr, dv, te):
        d["text"] = d["text"].fillna("").astype(str)
        d["words"] = d["text"].str.split().str.len()
        d["wset"] = d["text"].map(words_of)

    # ---------- 1. flag words from TRAIN ----------
    n1, n0 = int((tr.is_humor == 1).sum()), int((tr.is_humor == 0).sum())
    df1, df0 = {}, {}
    for ws, y in zip(tr["wset"], tr["is_humor"]):
        tgt = df1 if y == 1 else df0
        for w in ws:
            tgt[w] = tgt.get(w, 0) + 1
    vocab = [w for w in set(df1) | set(df0) if df1.get(w, 0) + df0.get(w, 0) >= MIN_DF and len(w) > 1]
    rows = []
    a = 0.5
    for w in vocab:
        c1, c0 = df1.get(w, 0), df0.get(w, 0)
        lo = np.log((c1 + a) / (n1 - c1 + a)) - np.log((c0 + a) / (n0 - c0 + a))   # log odds ratio of being in a humorous text
        se = np.sqrt(1 / (c1 + a) + 1 / (n1 - c1 + a) + 1 / (c0 + a) + 1 / (n0 - c0 + a))
        in_te = te["wset"].map(lambda s: w in s)
        te_n, te_h = int(in_te.sum()), int(te.loc[in_te, "is_humor"].sum())
        rows.append({"word": w, "stopword": w in ENGLISH_STOP_WORDS, "train_texts_with_word": c1 + c0,
                     "train_P(humorous|word)": round(c1 / (c1 + c0), 3), "log_odds": round(lo, 3), "z": round(lo / se, 2),
                     "test_texts_with_word": te_n, "test_P(humorous|word)": round(te_h / te_n, 3) if te_n else np.nan})
    fw = pd.DataFrame(rows)
    base_rate = n1 / (n1 + n0)
    fw["direction"] = np.where(fw["z"] > 0, "funny flag", "unfunny flag")
    top = pd.concat([fw[fw.z > 0].nlargest(TOP_K, "z"), fw[fw.z < 0].nsmallest(TOP_K, "z")])
    top.to_csv(OUT / "flag_words.csv", index=False)
    print(f"train base rate of humorous texts: {base_rate:.3f}")
    for d, label in (("funny flag", "FUNNY-FLAG WORDS (top 20 content words, train)"), ("unfunny flag", "UNFUNNY-FLAG WORDS (top 20 content words, train)")):
        sub = fw[(fw.direction == d) & (~fw.stopword)]
        sub = sub.nlargest(20, "z") if d == "funny flag" else sub.nsmallest(20, "z")
        print("\n" + label); print(sub[["word", "train_texts_with_word", "train_P(humorous|word)", "test_texts_with_word", "test_P(humorous|word)"]].to_string(index=False))
    print("\nTop stopword-type flags (function words, train):")
    for d in ("funny flag", "unfunny flag"):
        sub = fw[(fw.direction == d) & (fw.stopword)]
        sub = sub.nlargest(8, "z") if d == "funny flag" else sub.nsmallest(8, "z")
        print(d, list(zip(sub.word, sub["train_P(humorous|word)"])))

    # ---------- 2. examples: corroborating and contrasting (train, offense_rating < 1, <= 30 words) ----------
    rng = np.random.default_rng(SEED)
    ex_rows = []
    safe = tr[(tr.offense_rating < 1) & (tr.words <= 30)]
    pick = []
    for d in ("funny flag", "unfunny flag"):
        sub = fw[(fw.direction == d) & (~fw.stopword)]
        sub = sub.nlargest(12, "z") if d == "funny flag" else sub.nsmallest(12, "z")
        pick += [(w, d) for w in sub.word]
    for w, d in pick:
        has = safe[safe["wset"].map(lambda s: w in s)]
        want_agree = 1 if d == "funny flag" else 0
        agree, contrast = has[has.is_humor == want_agree], has[has.is_humor != want_agree]
        for kind, frame in (("agrees with the flag", agree), ("contradicts the flag", contrast)):
            for _, r in frame.sample(min(2, len(frame)), random_state=int(rng.integers(1e6))).iterrows():
                ex_rows.append({"word": w, "flag": d, "example_type": kind, "is_humor": int(r.is_humor), "text": r.text})
    pd.DataFrame(ex_rows).to_csv(OUT / "flag_word_examples.csv", index=False)

    # ---------- 3. accuracy by length (test) ----------
    base = pd.read_csv(RES / "baseline_predictions.csv").set_index("id")
    trans = pd.read_csv(RES / "transformer_results_extended2" / "transformer_predictions.csv").set_index("id")
    te = te.set_index("id", drop=False)
    P = pd.DataFrame(index=te.index)
    P["naive_bayes_tuned"] = base["naive_bayes_dev_tuned_prob"]
    P["logreg_tuned"] = base["tfidf_logistic_dev_tuned_prob"]
    P["distilbert_full_mean3"] = trans[["p_full_seed0", "p_full_seed1", "p_full_seed2"]].mean(axis=1)
    P["distilbert_lora_mean3"] = trans[["p_lora_seed0", "p_lora_seed1", "p_lora_seed2"]].mean(axis=1)
    y = te["is_humor"].to_numpy()
    edges = [0, 10, 15, 20, 25, 30, 40, 100]
    labels = ["1-10", "11-15", "16-20", "21-25", "26-30", "31-40", "41+"]
    te["len_bin"] = pd.cut(te.words, edges, labels=labels)
    rows = []
    for lb in labels:
        m = (te.len_bin == lb).to_numpy()
        for cls, cm in (("all", np.ones(len(y), bool)), ("humorous", y == 1), ("not humorous", y == 0)):
            mm = m & cm
            if mm.sum() == 0:
                continue
            row = {"words": lb, "class": cls, "n": int(mm.sum())}
            for model in P.columns:
                k = int((((P[model].to_numpy() >= 0.5).astype(int) == y) & mm).sum())
                lo, hi = wilson(k, int(mm.sum()))
                row[model] = round(k / mm.sum(), 3)
                if model == "distilbert_full_mean3":
                    row["full_ci_lo"], row["full_ci_hi"] = round(lo, 3), round(hi, 3)
            rows.append(row)
    al = pd.DataFrame(rows)
    al.to_csv(OUT / "accuracy_by_length.csv", index=False)
    print("\nACCURACY BY LENGTH (test; words per text)"); print(al[al["class"] == "all"].drop(columns="class").to_string(index=False))
    print("\n... by class"); print(al[al["class"] != "all"][["words", "class", "n", "naive_bayes_tuned", "distilbert_full_mean3"]].to_string(index=False))

    # ---------- 4. do short texts contain flag words more often? and what happens when they do ----------
    flags = set(fw[(fw.direction == "funny flag") & (~fw.stopword)].nlargest(20, "z").word)
    te["has_flag"] = te["wset"].map(lambda s: bool(s & flags))
    rows = []
    for lb in labels:
        m = te.len_bin == lb
        for cls, cm in (("humorous", te.is_humor == 1), ("not humorous", te.is_humor == 0)):
            g = te[m & cm]
            if len(g) == 0:
                continue
            rows.append({"words": lb, "class": cls, "n": len(g), "share containing a funny-flag word": round(g.has_flag.mean(), 3)})
    fl = pd.DataFrame(rows)
    fl.to_csv(OUT / "flag_words_by_length.csv", index=False)
    print("\nFUNNY-FLAG WORDS used:", sorted(flags))
    print(fl.pivot(index="words", columns="class", values="share containing a funny-flag word").reindex(labels).to_string())
    print("\nP(humorous | text contains a funny-flag word) on test:", round(te[te.has_flag].is_humor.mean(), 3), "n =", int(te.has_flag.sum()),
          "| without a flag word:", round(te[~te.has_flag].is_humor.mean(), 3), "n =", int((~te.has_flag).sum()))
    for model in P.columns:
        pred = (P[model].to_numpy() >= 0.5).astype(int)
        nh = (y == 0)
        fp_flag = ((pred == 1) & nh & te.has_flag.to_numpy()).sum() / max(1, (nh & te.has_flag.to_numpy()).sum())
        fp_noflag = ((pred == 1) & nh & ~te.has_flag.to_numpy()).sum() / max(1, (nh & ~te.has_flag.to_numpy()).sum())
        short = (te.words <= 15).to_numpy()
        fp_short_flag = ((pred == 1) & nh & short & te.has_flag.to_numpy()).sum() / max(1, (nh & short & te.has_flag.to_numpy()).sum())
        print(f"{model:24s} false-positive rate on NON-humorous texts: with flag word {fp_flag:.2f} (n={int((nh & te.has_flag.to_numpy()).sum())}), "
              f"without {fp_noflag:.2f}; short (<=15 words) with flag: {fp_short_flag:.2f} (n={int((nh & short & te.has_flag.to_numpy()).sum())})")

    # ---------- 5. tricky sentences and automatic edits, baselines only ----------
    p = pd.read_csv(RES / "baselines_tuned.csv").set_index("model")["params"]
    pn, pl = ast.literal_eval(p["naive_bayes_dev_tuned"]), ast.literal_eval(p["tfidf_logistic_dev_tuned"])
    nb = make_pipeline(CountVectorizer(ngram_range=(1, pn["ngram"])), MultinomialNB(alpha=pn["alpha"])).fit(tr.text, tr.is_humor)
    lr = make_pipeline(TfidfVectorizer(ngram_range=(1, pl["ngram"]), min_df=2, sublinear_tf=True),
                       LogisticRegression(C=pl["C"], max_iter=2000, random_state=SEED)).fit(tr.text, tr.is_humor)
    tk = pd.read_csv("data/tricky-sentences.csv")
    tk["nb_score"] = nb.predict_proba(tk.text)[:, 1].round(3)
    tk["logreg_score"] = lr.predict_proba(tk.text)[:, 1].round(3)
    tk["nb_correct"] = ((tk.nb_score >= 0.5).astype(int) == tk.intended_label)
    tk["logreg_correct"] = ((tk.logreg_score >= 0.5).astype(int) == tk.intended_label)
    tk.to_csv(OUT / "tricky_scores_baselines.csv", index=False)
    print("\nTRICKY SENTENCES (baselines; our own intended labels, not annotator labels)")
    print(tk[["id", "category", "intended_label", "nb_score", "logreg_score", "nb_correct", "logreg_correct", "text"]].assign(text=tk.text.str[:60]).to_string(index=False))
    print("\nshare correct by category:"); print(tk.groupby("category")[["nb_correct", "logreg_correct"]].mean().round(2).to_string())

    nonh = te[te.is_humor == 0].text.tolist()
    edits = {"prepend 'My wife said: '": lambda t: "My wife said: " + t,
             "append ' lol'": lambda t: t + " lol",
             "final '.' becomes '?'": lambda t: t[:-1] + "?" if t.rstrip().endswith(".") else t}
    rows = []
    for name, f in edits.items():
        txts = [f(t) for t in nonh]
        for mname, m in (("naive_bayes_tuned", nb), ("logreg_tuned", lr)):
            before, after = m.predict_proba(nonh)[:, 1], m.predict_proba(txts)[:, 1]
            rows.append({"edit": name, "model": mname, "n_nonhumorous_texts": len(nonh), "mean_score_before": round(before.mean(), 3),
                         "mean_score_after": round(after.mean(), 3), "called_humorous_before": round((before >= .5).mean(), 3),
                         "called_humorous_after": round((after >= .5).mean(), 3)})
    ef = pd.DataFrame(rows)
    ef.to_csv(OUT / "edit_flip_baselines.csv", index=False)
    print("\nAUTOMATIC EDITS on the 385 non-humorous test texts (baselines)"); print(ef.to_string(index=False))


if __name__ == "__main__":
    main()
