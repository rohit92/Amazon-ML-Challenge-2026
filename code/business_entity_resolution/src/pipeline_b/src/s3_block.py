"""Stage 3: candidate generation (blocking).

For every country label present (open set, nothing hard-coded):
  forward : each S1 -> top-kf nearest S2 and top-kf nearest S3 (bi-encoder cosine)
  reverse : each S2/S3 record -> top-kr nearest S1
Candidates = union of both directions. Reverse search matches the data structure
(each S2/S3 record belongs to at most one S1) and adds recall cheaply.

Output: BER_WORK/{split}_cands.npz with pair arrays and per-record statistics.
On train it also prints the blocking recall on the matcher S1 folds (not seen by
the bi-encoder).
"""
import argparse
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from biencoder import encode_hf, encode_tfidf, knn
from common import emb_texts, log, wpath

RANK_NA = 99


def run_jobs(jobs, emb, use_gpu):
    """jobs: list of (kind, q_idx, db_idx, k). Runs them spread over GPUs."""
    if use_gpu:
        import torch
        ng = max(1, torch.cuda.device_count())
    else:
        ng = 1
    load = [0.0] * ng
    plan = [[] for _ in range(ng)]
    for j in sorted(jobs, key=lambda j: -len(j[1]) * len(j[2])):
        d = int(np.argmin(load))
        plan[d].append(j)
        load[d] += len(j[1]) * len(j[2])

    def worker(d):
        res = []
        for kind, qi, di, k in plan[d]:
            log(f"    gpu{d} {kind}: {len(qi):,} x {len(di):,} k={k}")
            ix, sm = knn(emb[qi], emb[di], k, device=f"cuda:{d}" if use_gpu else None)
            res.append((kind, qi, di, ix, sm))
        return res

    with ThreadPoolExecutor(ng) as ex:
        out = [r for rr in ex.map(worker, range(ng)) for r in rr]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["train", "test"])
    ap.add_argument("--kf", type=int, default=8, help="forward neighbours per source")
    ap.add_argument("--kr", type=int, default=3, help="reverse neighbours (S1) per S2/S3 record")
    ap.add_argument("--backend", default="hf", choices=["hf", "tfidf"])
    ap.add_argument("--batch", type=int, default=2048)
    args = ap.parse_args()

    recs = pd.read_pickle(wpath(f"{args.split}_recs.pkl"))
    n = len(recs)
    src = recs.src.values
    country = recs.country.astype(str).values
    log(f"{args.split}: {n:,} records")

    texts = emb_texts(recs)
    if args.backend == "hf":
        emb = encode_hf(texts, wpath("biencoder"), batch=args.batch)
    else:
        emb = encode_tfidf(texts)
    del texts
    log(f"embeddings: {emb.shape}")

    jobs = []
    for c in sorted(set(country)):
        m = country == c
        i1, i2, i3 = (np.where(m & (src == k))[0] for k in (1, 2, 3))
        log(f"  country {c}: S1={len(i1):,} S2={len(i2):,} S3={len(i3):,}")
        jobs += [("f2", i1, i2, args.kf), ("f3", i1, i3, args.kf),
                 ("r", np.concatenate([i2, i3]), i1, args.kr)]
    res = run_jobs(jobs, emb, use_gpu=args.backend == "hf")
    del emb

    rev_best = np.full(n, np.nan, np.float32)
    rev_second = np.full(n, np.nan, np.float32)
    fwd_best2 = np.full(n, np.nan, np.float32)
    fwd_best3 = np.full(n, np.nan, np.float32)
    parts = []
    for kind, qi, di, ix, sm in res:
        k = ix.shape[1]
        ok = ix >= 0
        rows = np.repeat(np.arange(len(qi)), k).reshape(len(qi), k)
        ranks = np.tile(np.arange(k, dtype=np.int16), (len(qi), 1))
        q = qi[rows[ok]]
        d = di[ix[ok]]
        s = sm[ok]
        r = ranks[ok]
        if kind == "r":
            rev_best[qi] = sm[:, 0]
            if k > 1:
                rev_second[qi] = sm[:, 1]
            parts.append(pd.DataFrame({"a": d, "b": q, "cos": s, "rank_f": RANK_NA, "rank_r": r}))
        else:
            (fwd_best2 if kind == "f2" else fwd_best3)[qi] = sm[:, 0]
            parts.append(pd.DataFrame({"a": q, "b": d, "cos": s, "rank_f": r, "rank_r": RANK_NA}))
    P = pd.concat(parts, ignore_index=True)
    del parts, res
    P = P.groupby(["a", "b"], sort=False).agg(cos=("cos", "max"), rank_f=("rank_f", "min"),
                                              rank_r=("rank_r", "min")).reset_index()
    a, b = P.a.values.astype(np.int64), P.b.values.astype(np.int64)
    cos = P.cos.values.astype(np.float32)
    rank_f, rank_r = P.rank_f.values.astype(np.int16), P.rank_r.values.astype(np.int16)
    del P
    b_ncand = np.bincount(b, minlength=n).astype(np.int32)
    a_ncand = np.bincount(a, minlength=n).astype(np.int32)
    b_maxcos = np.full(n, np.nan, np.float32)
    s = pd.Series(cos).groupby(b).max()
    b_maxcos[s.index.values] = s.values
    log(f"candidate pairs: {len(a):,} | per S1 mean {len(a) / max(1, (src == 1).sum()):.1f}")

    for c in sorted(set(country)):
        m1 = (country == c) & (src == 1)
        log(f"  [{c}] median top-1 cosine S1->S2 {np.nanmedian(fwd_best2[m1]):.3f} "
            f"S1->S3 {np.nanmedian(fwd_best3[m1]):.3f} | cands/S1 {a_ncand[m1].mean():.1f}")
    np.savez(wpath(f"{args.split}_cands.npz"), a=a.astype(np.int32), b=b.astype(np.int32), cos=cos, rank_f=rank_f, rank_r=rank_r,
             rev_best=rev_best, rev_second=rev_second, fwd_best2=fwd_best2, fwd_best3=fwd_best3,
             b_ncand=b_ncand, a_ncand=a_ncand, b_maxcos=b_maxcos)

    if args.split == "train":
        recall_report(recs, a, b, rank_f, rank_r)


def recall_report(recs, a, b, rank_f, rank_r):
    gt = np.load(wpath("train_gt.npz"))
    sp = np.load(wpath("train_split.npz"))
    ev = np.concatenate([sp["mtr"], sp["mva"]])
    n = len(recs)
    ga, gb = gt["a"], gt["b"]
    m = np.isin(ga, ev)
    ga, gb = ga[m], gb[m]
    key = a * n + b
    o = np.argsort(key)
    ks = key[o]
    gk = ga * n + gb
    pos = np.clip(np.searchsorted(ks, gk), 0, len(ks) - 1)
    found = ks[pos] == gk
    rf = np.where(found, rank_f[o][pos], RANK_NA)
    rr = np.where(found, rank_r[o][pos], RANK_NA)
    log(f"BLOCKING RECALL on {len(ev):,} held-out S1 ({len(gk):,} true pairs): {found.mean():.4f}")
    ctry = recs.country.astype(str).values[ga]
    srcb = recs.src.values[gb]
    for c in sorted(set(ctry)):
        mm = ctry == c
        log(f"  [{c}] recall {found[mm].mean():.4f}")
    for s in (2, 3):
        log(f"  [S{s}] recall {found[srcb == s].mean():.4f}")
    for kf in (1, 2, 3, 5, 8):
        for kr in (0, 1, 2, 3):
            log(f"  recall fwd_rank<{kf} or rev_rank<{kr}: {((rf < kf) | (rr < kr)).mean():.4f}")
    miss = pd.Series(~found).groupby(ga).sum()
    log(f"  S1 with all matches recovered: {(miss == 0).mean():.4f}")
    am = np.isin(a, ev)
    log(f"  candidates per held-out S1: {am.sum() / len(ev):.1f}")


if __name__ == "__main__":
    main()
