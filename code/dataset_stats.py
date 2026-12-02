"""Descriptive statistics of the HaHackathon Task 1a data (train, dev, test).

Writes to results/analysis/:
  dataset_summary.csv          split sizes and class balance
  dataset_length_by_class.csv  words and characters per text, by split and class
  dataset_style_cues.csv       share of texts with ?, !, hashtags, @mentions, URLs, emoji, digits, ...
  dataset_ratings.csv          annotator humor / controversy / offense ratings by class
  dataset_quality.csv          missing, empty and duplicate texts, and overlap between splits
  dataset_length_hist.png      distribution of words per text, by class

Usage (from repo root):  python code/dataset_stats.py
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd

RAW, OUT = Path("data/raw"), Path("results/analysis")
SEED = 42
EMOJI = re.compile("[\U0001F300-\U0001FAFF☀-➿\U0001F000-\U0001F2FF]")
CUES = {
    "contains ?": r"\?",
    "contains !": r"!",
    "contains hashtag (#word)": r"#\w+",
    "contains @mention": r"@\w+",
    "contains URL (http/www)": r"https?://|www\.",
    "contains emoji": EMOJI.pattern,
    "contains a digit": r"\d",
    "contains ...": r"\.\.\.|…",
    "contains a double quote": r"[\"“”]",
    "starts with RT": r"^RT\b",
}


def describe(s):
    q = s.quantile([0.25, 0.5, 0.75, 0.9])
    return {"mean": s.mean(), "sd": s.std(), "min": s.min(), "p25": q[0.25], "median": q[0.5],
            "p75": q[0.75], "p90": q[0.9], "max": s.max()}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    frames = {n: pd.read_csv(RAW / f"{n}.csv", encoding="utf-8-sig") for n in ("train", "dev", "test")}
    for n, d in frames.items():
        d["split"] = n
        d["text"] = d["text"].fillna("").astype(str)
        d["words"] = d["text"].str.split().str.len()
        d["chars"] = d["text"].str.len()
        d["class"] = d["is_humor"].map({1: "humorous", 0: "not humorous"})
    allx = pd.concat(frames.values(), ignore_index=True)

    # 1. sizes and balance
    rows = []
    for n, d in list(frames.items()) + [("all", allx)]:
        rows.append({"split": n, "texts": len(d), "humorous": int(d.is_humor.sum()),
                     "not_humorous": int((1 - d.is_humor).sum()), "humorous_share": round(d.is_humor.mean(), 3)})
    summ = pd.DataFrame(rows)
    summ.to_csv(OUT / "dataset_summary.csv", index=False)
    print("== split sizes and class balance"); print(summ.to_string(index=False))

    # 2. lengths
    rows = []
    for n, d in list(frames.items()) + [("all", allx)]:
        for cls, g in list(d.groupby("class")) + [("both", d)]:
            for unit in ("words", "chars"):
                rows.append({"split": n, "class": cls, "unit": unit, "n": len(g),
                             **{k: round(v, 2) for k, v in describe(g[unit]).items()}})
    ln = pd.DataFrame(rows)
    ln.to_csv(OUT / "dataset_length_by_class.csv", index=False)
    print("\n== words per text (all splits)")
    print(ln[(ln.split == "all") & (ln.unit == "words")].drop(columns=["split", "unit"]).to_string(index=False))
    print("\n== characters per text (all splits)")
    print(ln[(ln.split == "all") & (ln.unit == "chars")].drop(columns=["split", "unit"]).to_string(index=False))
    print("\nshare of texts over 64 words (rough proxy for the 64-token cutoff): ",
          {c: round((g.words > 64).mean(), 4) for c, g in allx.groupby("class")})

    # 3. style cues (what kind of text is it?)
    rows = []
    for name, pat in CUES.items():
        rx = re.compile(pat)
        has = allx["text"].map(lambda t: bool(rx.search(t)))
        rows.append({"cue": name, **{c: round(has[allx["class"] == c].mean(), 3) for c in ("humorous", "not humorous")},
                     "all": round(has.mean(), 3)})
    # capitalisation and sentence-ish cues
    caps = allx["text"].map(lambda t: sum(w.isupper() and len(w) > 1 for w in t.split()) / max(1, len(t.split())))
    sent = allx["text"].map(lambda t: max(1, len(re.findall(r"[.!?]+(\s|$)", t))))
    for label, series in (("mean share of ALL-CAPS words", caps), ("mean sentences per text", sent)):
        rows.append({"cue": label, **{c: round(series[allx["class"] == c].mean(), 3) for c in ("humorous", "not humorous")},
                     "all": round(series.mean(), 3)})
    cues = pd.DataFrame(rows)
    cues.to_csv(OUT / "dataset_style_cues.csv", index=False)
    print("\n== style cues (share of texts unless stated)"); print(cues.to_string(index=False))

    # 4. annotator ratings
    rows = []
    for c, g in allx.groupby("class"):
        rows.append({"class": c, "n": len(g),
                     "humor_rating present": int(g.humor_rating.notna().sum()),
                     "humor_rating mean": round(g.humor_rating.mean(), 3) if g.humor_rating.notna().any() else np.nan,
                     "humor_rating sd": round(g.humor_rating.std(), 3) if g.humor_rating.notna().any() else np.nan,
                     "humor_rating min-max": f"{g.humor_rating.min():.2f}-{g.humor_rating.max():.2f}" if g.humor_rating.notna().any() else "-",
                     "controversial share": round(g.humor_controversy.mean(), 3) if g.humor_controversy.notna().any() else np.nan,
                     "offense_rating mean": round(g.offense_rating.mean(), 3),
                     "offense_rating sd": round(g.offense_rating.std(), 3),
                     "share offense >= 1.5": round((g.offense_rating >= 1.5).mean(), 3),
                     "share offense == 0": round((g.offense_rating == 0).mean(), 3)})
    rat = pd.DataFrame(rows)
    rat.to_csv(OUT / "dataset_ratings.csv", index=False)
    print("\n== annotator ratings"); print(rat.T.to_string(header=False))

    # 5. quality and overlap
    norm = allx["text"].str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    allx["norm"] = norm
    sets = {n: set(allx.loc[allx.split == n, "norm"]) for n in frames}
    q = [("empty or missing texts", int((allx.text.str.strip() == "").sum())),
         ("duplicate texts within train", int(allx[allx.split == "train"].norm.duplicated().sum())),
         ("duplicate texts within test", int(allx[allx.split == "test"].norm.duplicated().sum())),
         ("test texts that also appear in train", len(sets["test"] & sets["train"])),
         ("dev texts that also appear in train", len(sets["dev"] & sets["train"])),
         ("test texts that also appear in dev", len(sets["test"] & sets["dev"])),
         ("duplicate ids across splits", int(allx.id.duplicated().sum()))]
    qd = pd.DataFrame(q, columns=["check", "count"])
    qd.to_csv(OUT / "dataset_quality.csv", index=False)
    print("\n== data quality"); print(qd.to_string(index=False))
    toks = allx["text"].str.lower().str.findall(r"[a-z']+")
    for c in ("humorous", "not humorous"):
        t = toks[allx["class"] == c]
        vocab = set(w for ws in t for w in ws)
        n_tok = int(t.str.len().sum())
        print(f"{c}: {n_tok} word tokens, {len(vocab)} distinct words, type/token ratio {len(vocab) / n_tok:.3f}")

    # 6. plot
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        bins = np.arange(0, 81, 2)
        for cls, color in (("humorous", "#1f77b4"), ("not humorous", "#d95f02")):
            ax.hist(allx.loc[allx["class"] == cls, "words"].clip(upper=80), bins=bins, alpha=0.6, color=color,
                    label=f"{cls} (n={int((allx['class'] == cls).sum()):,}, median {allx.loc[allx['class'] == cls, 'words'].median():.0f} words)")
        ax.set_xlabel("words per text (capped at 80)"); ax.set_ylabel("number of texts")
        ax.set_title("Length of texts in the HaHackathon data (train + dev + test)")
        ax.grid(alpha=0.3); ax.legend(frameon=False)
        fig.tight_layout(); fig.savefig(OUT / "dataset_length_hist.png", dpi=200)
        print("\nsaved dataset_length_hist.png")
    except ImportError:
        print("\nmatplotlib not installed; skipped the histogram")

    # 7. a few examples (offense rating 0 and short only)
    rng = np.random.default_rng(SEED)
    print("\n== random short examples with offense_rating 0 (for slides)")
    for cls in ("humorous", "not humorous"):
        pool = allx[(allx["class"] == cls) & (allx.offense_rating == 0) & (allx.words <= 25)]
        for t in pool.sample(3, random_state=int(rng.integers(1e6))).text:
            print(f"[{cls}] {t}")


if __name__ == "__main__":
    main()
