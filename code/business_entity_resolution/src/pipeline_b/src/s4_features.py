"""Stage 4: pair features for the matcher.

compute_features() is shared by training (this script, --split train) and inference
(s6_predict.py). All features are country-agnostic (country is never a feature), so
the model transfers to unseen countries such as France.

Feature groups
  blocking   : cosine, forward/reverse ranks, competition vs. best S1 for the same b
  name       : rapidfuzz ratios on normalised / core / compact names, TF-IDF cosines,
               legal-form agreement, domain / native-script flags, lengths
  address    : rapidfuzz ratios, word TF-IDF cosine, house-number agreement, emptiness
  context    : each value minus the best value among the same S1's candidates
"""
import argparse
import json

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process
from rapidfuzz.distance import JaroWinkler
from sklearn.feature_extraction.text import TfidfVectorizer

from common import log, wpath

STR_FEATS = [
    ("nm_ratio", "name_n", fuzz.ratio), ("nm_tsort", "name_n", fuzz.token_sort_ratio),
    ("nm_tset", "name_n", fuzz.token_set_ratio), ("nm_partial", "name_n", fuzz.partial_ratio),
    ("core_ratio", "name_core", fuzz.ratio), ("core_tsort", "name_core", fuzz.token_sort_ratio),
    ("core_tset", "name_core", fuzz.token_set_ratio),
    ("core_jw", "name_core", JaroWinkler.normalized_similarity),
    ("cmp_ratio", "name_cmp", fuzz.ratio), ("cmp_partial", "name_cmp", fuzz.partial_ratio),
    ("ad_ratio", "addr_n", fuzz.ratio), ("ad_tsort", "addr_n", fuzz.token_sort_ratio),
    ("ad_tset", "addr_n", fuzz.token_set_ratio), ("ad_partial", "addr_n", fuzz.partial_ratio),
    ("n1_ratio", "n1s", fuzz.ratio),
]
TFIDF_FEATS = [
    ("tf_name_w", "name_n", dict(analyzer="word", token_pattern=r"\S+")),
    ("tf_core_c", "name_core", dict(analyzer="char_wb", ngram_range=(3, 3))),
    ("tf_addr_w", "addr_n", dict(analyzer="word", token_pattern=r"\S+")),
]
CTX_FEATS = ["cos", "core_tset", "core_ratio", "nm_tset", "ad_tset", "tf_addr_w", "tf_core_c"]
CHUNK = 2_000_000


def _pair_str(recs, col, A, B, scorer):
    vals = recs[col].values
    out = np.empty(len(A), np.float32)
    for s in range(0, len(A), CHUNK):
        out[s:s + CHUNK] = process.cpdist(vals[A[s:s + CHUNK]], vals[B[s:s + CHUNK]],
                                          scorer=scorer, workers=-1)
    return out


def _pair_tfidf(recs, col, A, B, kw):
    uniq = np.unique(np.concatenate([A, B]))
    vec = TfidfVectorizer(sublinear_tf=True, dtype=np.float32, lowercase=False, **kw)
    try:
        X = vec.fit_transform(recs[col].values[uniq]).tocsr()
    except ValueError:                                  # empty vocabulary
        return np.zeros(len(A), np.float32)
    ia, ib = np.searchsorted(uniq, A), np.searchsorted(uniq, B)
    out = np.empty(len(A), np.float32)
    for s in range(0, len(A), CHUNK):
        out[s:s + CHUNK] = np.asarray(X[ia[s:s + CHUNK]].multiply(X[ib[s:s + CHUNK]]).sum(1)).ravel()
    return out


def compute_features(recs, C, A, B, cos, rank_f, rank_r):
    """recs: record table; C: npz of blocking stats; A/B: pair indices. Returns DataFrame."""
    F = {}
    F["cos"] = cos
    F["rank_f"] = rank_f.astype(np.float32)
    F["rank_r"] = rank_r.astype(np.float32)
    rb = C["rev_best"][B]
    F["b_rev_best"] = rb
    F["cos_m_revbest"] = cos - rb
    F["b_rev_gap"] = rb - C["rev_second"][B]
    F["cos_m_bmax"] = cos - C["b_maxcos"][B]
    srcb = recs.src.values[B]
    F["is_s3"] = (srcb == 3).astype(np.float32)
    fb = np.where(srcb == 2, C["fwd_best2"][A], C["fwd_best3"][A])
    F["a_fwd_best"] = fb
    F["cos_m_fwdbest"] = cos - fb
    F["a_ncand"] = C["a_ncand"][A].astype(np.float32)
    F["b_ncand"] = C["b_ncand"][B].astype(np.float32)

    for name, col, scorer in STR_FEATS:
        F[name] = _pair_str(recs, col, A, B, scorer)
        log(f"    {name}")
    for name, col, kw in TFIDF_FEATS:
        F[name] = _pair_tfidf(recs, col, A, B, kw)
        log(f"    {name}")

    for c in ("core_len", "addr_len", "ntok_core"):
        va, vb = recs[c].values[A].astype(np.float32), recs[c].values[B].astype(np.float32)
        F[f"{c}_a"], F[f"{c}_b"] = va, vb
    F["b_addr_empty"] = (recs.addr_len.values[B] == 0).astype(np.float32)
    F["b_dom"] = recs.dom.values[B].astype(np.float32)
    F["b_nat"] = recs.nat.values[B].astype(np.float32)
    la, lb = recs.legal.values[A], recs.legal.values[B]
    F["legal_a"] = (la != "").astype(np.float32)
    F["legal_b"] = (lb != "").astype(np.float32)
    F["legal_eq"] = ((la == lb) & (la != "")).astype(np.float32)
    s1m = recs.src.values == 1
    for col, nm in (("name_core", "core"), ("name_n", "name")):
        vc = recs[col][s1m].value_counts()
        dup = recs[col].map(vc).fillna(0).values.astype(np.float32)
        F[f"a_{nm}_dup"] = dup[A]          # how many S1 share this S1's name
        F[f"b_{nm}_dup"] = dup[B]          # how many S1 carry the S2/S3 record's name
    F["core_exact"] = (recs.name_core.values[A] == recs.name_core.values[B]).astype(np.float32)
    F["addr_exact"] = (recs.addr_n.values[A] == recs.addr_n.values[B]).astype(np.float32)

    na = [recs[f"n{j}"].values[A] for j in (1, 2, 3)]
    nb = [recs[f"n{j}"].values[B] for j in (1, 2, 3)]
    both = (na[0] >= 0) & (nb[0] >= 0)
    F["n1_both"] = both.astype(np.float32)
    F["n1_eq"] = (both & (na[0] == nb[0])).astype(np.float32)
    F["n1_logdiff"] = np.where(both, np.log1p(np.abs(na[0] - nb[0])), -1).astype(np.float32)
    anyeq = np.zeros(len(A), np.float32)
    for x in na:
        for y in nb:
            anyeq += ((x >= 0) & (x == y))
    F["num_any_eq"] = anyeq
    F["a_nnum"] = sum((x >= 0) for x in na).astype(np.float32)
    F["b_nnum"] = sum((y >= 0) for y in nb).astype(np.float32)

    df = pd.DataFrame(F)
    g = df.groupby(A, sort=False)
    for c in CTX_FEATS:
        df[f"{c}_m_amax"] = df[c] - g[c].transform("max")
    df["cos_rank_a"] = g["cos"].rank(ascending=False, method="first").astype(np.float32)
    return df.astype(np.float32).replace([np.inf, -np.inf], np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train", choices=["train"])
    ap.parse_args()

    recs = pd.read_pickle(wpath("train_recs.pkl"))
    C = dict(np.load(wpath("train_cands.npz")))
    C["a"], C["b"] = C["a"].astype(np.int64), C["b"].astype(np.int64)
    sp = np.load(wpath("train_split.npz"))
    gt = np.load(wpath("train_gt.npz"))
    sel_s1 = np.concatenate([sp["mtr"], sp["mva"]])
    m = np.isin(C["a"], sel_s1)
    A, B = C["a"][m], C["b"][m]
    log(f"pairs for matcher: {len(A):,}")
    X = compute_features(recs, C, A, B, C["cos"][m], C["rank_f"][m], C["rank_r"][m])
    n = len(recs)
    y = np.isin(A * n + B, gt["a"] * n + gt["b"]).astype(np.int8)
    is_val = np.isin(A, sp["mva"]).astype(np.int8)
    log(f"positive rate {y.mean():.4f} | val pairs {is_val.sum():,}")
    np.save(wpath("train_X.npy"), X.values.astype(np.float16))
    np.savez(wpath("train_pairs.npz"), a=A, b=B, y=y, is_val=is_val)
    with open(wpath("feature_names.json"), "w") as f:
        json.dump(list(X.columns), f)
    log(f"saved {X.shape[1]} features")


if __name__ == "__main__":
    main()
