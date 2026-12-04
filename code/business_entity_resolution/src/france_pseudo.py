"""Self-training data for a country with no training labels (France).

The cross-encoder never saw French text in training, and France is where the test uncertainty stays
high. From a finished run's TEST predictions (stage 2) we take the pairs the pipeline is already
sure about, as pseudo-labels, to adapt the cross-encoder to French names/addresses:
    positive: predicted link with stage-2 probability >= POS_P
    negative: stage-2 probability <= NEG_P among the S1's 8 most similar candidates (hard ones)
Only the provided test inputs are used (no external data), and no test labels exist.

With --other (a second pipeline's test probabilities: source1_entity_id, candidate_entity_id, p),
a pair is a pseudo-positive only if BOTH pipelines give >= POS_P, and a pseudo-negative only if
neither pipeline gives more than NEG_P: agreement of two independent pipelines gives cleaner labels.

With --s1s1 K, K certain negatives are added: pairs of DIFFERENT Source-1 records of that country
that look alike (Source 1 is deduplicated, so two S1 records are never the same business). These
teach exactly the country's hard case: generic names / shared addresses of distinct businesses.

Output: <WORK_DIR>/pseudo_fr.parquet with columns a, b (record texts), y, s1_id, t_id.
Usage: python france_pseudo.py [--country France] [--n 150000] [--other THEIR_TEST.tsv.gz --other-col p_final]
"""
import argparse
import json

import numpy as np
import pandas as pd

import config
from blocking import load_split
from decide import apply_rule
from features import group_rank


def record_text(name: str, addr: str) -> str:
    """Same text format as train_ce.record_text (kept here so this script does not need torch)."""
    return f"{name} | {addr}" if addr else name

POS_P, NEG_P = 0.97, 0.03


def s1_lookalike_negatives(country: str, k: int, min_cos: float = 0.5, seed: int = config.SEED) -> pd.DataFrame:
    """Up to k pairs of distinct, similar-looking S1 records of one country (certain non-matches)."""
    from concurrent.futures import ProcessPoolExecutor

    import scipy.sparse as sp
    from sklearn.preprocessing import normalize as l2_normalize
    from sparse_dot_topn import sp_matmul_topn

    from blocking import W_ADDR, W_NAME
    from vectorize import hash_counts, tfidf

    r = load_split("test", ["id", "name", "addr", "country", "name_core", "name_skel", "addr_clean"])[0]
    r = r[r["country"].astype(str) == country].reset_index(drop=True)
    with ProcessPoolExecutor(max_workers=config.N_JOBS) as pool:
        xn = tfidf(hash_counts((r["name_core"] + "|" + r["name_skel"]).tolist(), "name", pool), max_df=0.005)
        xa = tfidf(hash_counts(r["addr_clean"].tolist(), "addr", pool), max_df=0.005)
    x = l2_normalize(sp.hstack([xn * W_NAME, xa * W_ADDR], format="csr")).astype(np.float32)
    x.sort_indices()
    xt = x.T.tocsr()
    xt.sort_indices()
    rows, cols, vals = [], [], []
    for st in range(0, x.shape[0], 50_000):
        m = sp_matmul_topn(x[st:st + 50_000], xt, top_n=6, threshold=min_cos, n_threads=config.MATMUL_THREADS).tocoo()
        rows.append(m.row + st); cols.append(m.col); vals.append(m.data)
    i, j = np.concatenate(rows), np.concatenate(cols)
    keep = i < j                                                  # distinct records, each pair once
    i, j = i[keep], j[keep]
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(i), min(k, len(i)), replace=False)
    i, j = i[pick], j[pick]
    print(f"{country}: {keep.sum():,} look-alike S1-S1 pairs (cos >= {min_cos}), using {len(i):,} as negatives", flush=True)
    nm, ad, ids = r["name"].to_numpy(), r["addr"].to_numpy(), r["id"].to_numpy()
    return pd.DataFrame({"a": [record_text(x_, z) for x_, z in zip(nm[i], ad[i])],
                         "b": [record_text(x_, z) for x_, z in zip(nm[j], ad[j])],
                         "y": np.zeros(len(i), dtype=np.float32), "s1_id": ids[i], "t_id": ids[j]})


def main(country: str, n: int, other=None, other_col=None, ours_probs="test_probs_stage2.npy",
         out_name="pseudo_fr.parquet", s1s1: int = 0, cotrain: int = 0):
    s1, t = load_split("test", ["id", "name", "addr", "country"])
    c = pd.read_parquet(config.WORK_DIR / "test_cands.parquet", columns=["s1", "t", "cos_comb"])
    q = np.load(config.WORK_DIR / ours_probs)
    dec = json.loads((config.WORK_DIR / "stage2_decision.json").read_text())
    a, b = c["s1"].to_numpy(), c["t"].to_numpy()
    keep = apply_rule(a, b, q, dec)
    rank, _, _ = group_rank(a, c["cos_comb"].to_numpy())
    in_country = s1["country"].astype(str).to_numpy()[a] == country
    pos_ok = in_country & keep & (q >= POS_P)
    neg_ok = in_country & ~keep & (q <= NEG_P) & (rank < 8)
    if other:
        th = pd.read_csv(other, sep="\t")
        other_col = other_col or th.columns[2]
        nt = np.int64(len(t))
        ka = pd.Index(s1["id"]).get_indexer(th.iloc[:, 0]).astype(np.int64)
        kb = pd.Index(t["id"]).get_indexer(th.iloc[:, 1]).astype(np.int64)
        good = (ka >= 0) & (kb >= 0)
        po = pd.Series(th[other_col].to_numpy()[good], index=ka[good] * nt + kb[good])
        po = po.groupby(level=0).max()
        mine = a.astype(np.int64) * nt + b.astype(np.int64)
        p_other = po.reindex(mine).to_numpy()                 # NaN where the other pipeline has no such pair
        pos_ok &= p_other >= POS_P
        neg_ok &= np.isnan(p_other) | (p_other <= NEG_P)
        print(f"agreement with {other}: positives {pos_ok.sum():,}, negatives {neg_ok.sum():,}", flush=True)
    rng = np.random.default_rng(config.SEED)
    co_pos = co_neg = np.zeros(0, dtype=np.int64)
    if other and cotrain > 0:
        # Co-training: the OTHER pipeline is sure, ours is not (0.1 < q < 0.9). Agreement pairs teach
        # our model little it does not know already; these are where the two views disagree.
        # Positives must be the record's best S1 under the other pipeline, and our model must not
        # prefer another S1 for the record with p >= 0.5 (mutual-nearest-neighbour style check).
        unsure = in_country & (q > 0.1) & (q < 0.9)
        po_ = np.nan_to_num(p_other, nan=-1.0)
        order = np.lexsort((-po_, b))
        first = np.r_[True, b[order][1:] != b[order][:-1]]
        other_best = np.zeros(len(b), dtype=bool)
        other_best[order[first]] = True
        order = np.lexsort((-q, b))
        first = np.r_[True, b[order][1:] != b[order][:-1]]
        ours_best = np.zeros(len(b), dtype=bool)
        ours_best[order[first]] = True
        best_q = np.zeros(int(b.max()) + 1, dtype=np.float32)
        best_q[b[order[first]]] = q[order[first]]
        co_pos = np.flatnonzero(unsure & (po_ >= POS_P) & other_best & (ours_best | (best_q[b] < 0.5)))
        co_neg = np.flatnonzero(unsure & (po_ >= 0) & (po_ <= NEG_P) & (rank < 8))
        print(f"co-training candidates (other sure, ours unsure): positives {len(co_pos):,}, negatives {len(co_neg):,}",
              flush=True)
        co_pos = rng.choice(co_pos, min(cotrain, len(co_pos)), replace=False)
        co_neg = rng.choice(co_neg, min(cotrain, len(co_neg)), replace=False)
    pos = np.flatnonzero(pos_ok)
    neg = np.flatnonzero(neg_ok)
    pos = rng.choice(pos, min(n, len(pos)), replace=False)
    neg = rng.choice(neg, min(n, len(neg)), replace=False)
    pos, neg = np.concatenate([pos, co_pos]), np.concatenate([neg, co_neg])
    idx = np.concatenate([pos, neg])
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))].astype(np.float32)
    out = pd.DataFrame({
        "a": [record_text(x, z) for x, z in zip(s1["name"].to_numpy()[a[idx]], s1["addr"].to_numpy()[a[idx]])],
        "b": [record_text(x, z) for x, z in zip(t["name"].to_numpy()[b[idx]], t["addr"].to_numpy()[b[idx]])],
        "y": y,
        "s1_id": s1["id"].to_numpy()[a[idx]],
        "t_id": t["id"].to_numpy()[b[idx]],
    })
    if s1s1 > 0:
        out = pd.concat([out, s1_lookalike_negatives(country, s1s1)], ignore_index=True)
    out = out.sample(frac=1.0, random_state=config.SEED)
    out.to_parquet(config.WORK_DIR / out_name, index=False)
    print(f"{country}: {len(pos):,} pseudo-positive + {len(neg):,} pseudo-negative pairs "
          f"(of them co-training {len(co_pos):,} + {len(co_neg):,}) -> {out_name}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--country", default="France")
    ap.add_argument("--n", type=int, default=150_000)
    ap.add_argument("--other", default=None, help="second pipeline's test probabilities (tsv/tsv.gz)")
    ap.add_argument("--other-col", default=None)
    ap.add_argument("--ours-probs", default="test_probs_stage2.npy", help="our stage-2 test probabilities (in WORK_DIR)")
    ap.add_argument("--out-name", default="pseudo_fr.parquet")
    ap.add_argument("--s1s1", type=int, default=0, help="add this many look-alike S1-S1 pairs as certain negatives")
    ap.add_argument("--cotrain", type=int, default=0,
                    help="add up to this many positives and negatives where the other pipeline is sure and ours is not")
    a = ap.parse_args()
    main(a.country, a.n, a.other, a.other_col, a.ours_probs, a.out_name, a.s1s1, a.cotrain)
