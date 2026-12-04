"""Record types that are almost always a TRUE copy of some S1 (in train), and how often an output links them.

  empty    : no address                                        (train: 97.7% true copies)
  short    : one short token of 2-5 letters as name (acronym)  (train: 98.8%)
  brand    : no name word occurs in ANY Source-1 name of the country (invented brand, website,
             heavily garbled name)                              (train: 95.6%)
  normal   : everything else                                   (train: ~71%)
Distractors are built from real S1 names, so they (almost) never fall in the first three types.
Per country: record count and the share the output links; for train the true-copy share.

Usage: python type_check.py OUT_DIR [OUT_DIR2 ...]      (folders relative to the project root)
"""
import argparse
import re
import unicodedata

import numpy as np
import pandas as pd

import config

STOP = {"inc", "llc", "ltd", "limited", "pvt", "private", "corp", "co", "company", "lp", "llp", "the", "and", "of",
        "de", "du", "des", "la", "le", "les", "sarl", "sas", "sasu", "sa", "sci", "eurl", "ei", "snc", "corporation",
        "incorporated", "l", "d", "et", "com", "www", "id", "fka", "formerly", "known", "as", "dba"}
_SPLIT = re.compile(r"[^a-z0-9]+")


def load(split, k):
    d = pd.read_csv(config.DATA_DIR / split / f"{split}_source{k}.tsv", sep="\t", dtype=str, keep_default_na=False)
    d.columns = ["id", "name", "addr", "country"]
    return d


def words(s):
    return [w for w in _SPLIT.split(unicodedata.normalize("NFKD", s.lower()).encode("ascii", "ignore").decode()) if w]


def record_types(split):
    s1 = load(split, 1)
    t = pd.concat([load(split, 2), load(split, 3)], ignore_index=True)
    voc = {}
    for c, names in s1.groupby("country")["name"]:
        voc[c] = set(w for n in names for w in words(n))
    tw = [words(n) for n in t["name"]]
    cn = t["country"].to_numpy()
    brand = np.array([bool(ws2) and all(w not in voc.get(c, ()) for w in ws2)
                      for ws2, c in ((([w for w in ws if w not in STOP and not w.isdigit()]), c) for ws, c in zip(tw, cn))])
    letters = t["name"].str.replace(r"[^A-Za-z]", "", regex=True).str.len()
    short = (t["name"].str.split().str.len() == 1) & letters.between(2, 5)
    empty = t["addr"].str.strip() == ""
    typ = np.select([empty.to_numpy(), short.to_numpy(), brand], ["empty", "short", "brand"], "normal")
    return t, typ


def main(outs):
    tr, ttr = record_types("train")
    gt = pd.read_csv(config.DATA_DIR / "train" / "train_ground_truth.tsv", sep="\t", dtype=str, keep_default_na=False)
    true_t = tr["id"].isin(set(i for x in gt.iloc[:, 1] for i in x.split(",") if i)).to_numpy()
    print("TRAIN: records | true-copy share")
    for ty in ("empty", "short", "brand", "normal"):
        m = ttr == ty
        print(f"  {ty:7s} {m.sum():10,} ({m.mean():.3f}) | {true_t[m].mean():.3f}")
    te, tte = record_types("test")
    links = {}
    for o in outs:
        m = pd.read_csv(config.PROJECT_ROOT / o / "matching_results.tsv", sep="\t", dtype=str, keep_default_na=False)
        links[o] = te["id"].isin(set(i for x in m.iloc[:, 1] for i in x.split(",") if i)).to_numpy()
    print(f"\nTEST: records | linked share by output ({', '.join(outs)})")
    for c in ("US", "India", "France"):
        mc = (te["country"] == c).to_numpy()
        for ty in ("empty", "short", "brand", "normal"):
            m = mc & (tte == ty)
            print(f"  {c:6s} {ty:7s} {m.sum():10,} ({m.sum() / mc.sum():.3f}) | " +
                  " / ".join(f"{links[o][m].mean():.3f}" for o in outs), flush=True)
    for c in ("US", "France"):
        idx = np.flatnonzero((te["country"] == c).to_numpy() & (tte == "brand") & ~links[outs[0]])
        ex = te.iloc[np.random.default_rng(0).choice(idx, min(12, len(idx)), replace=False)]
        print(f"\n{c}: unlinked 'brand' records (first output):")
        for n, a in zip(ex["name"], ex["addr"]):
            print(f"   {n} | {a}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("outs", nargs="+")
    main(ap.parse_args().outs)
