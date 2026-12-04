"""Which pipeline links the "must-belong" record types (type_check.py: short / brand / empty, 96-99%
true copies in train) in each test country, and do the two pipelines agree on the owner?

For every S2/S3 record: its best S1 under A alone, under B alone (exclusive best, linked if p >= 0.5),
and whether the A+B ensemble links it. Where one pipeline confidently links a must-belong record
that the other leaves unlinked, that pipeline's view is the useful one (co-training idea).

Usage: python pipe_compare.py B_TEST.tsv.gz [--ours-probs test_probs_stage2_r2.npy] [--decision ensemble_decision.json]
"""
import argparse
import json

import numpy as np
import pandas as pd

import config
from blocking import load_split
from decide import apply_rule
from type_check import record_types


def best_per_record(ti, si, p, n_t):
    """Per record: best S1 and its p over the given pairs (NaN p ignored)."""
    ok = ~np.isnan(p)
    ti, si, p = ti[ok], si[ok], p[ok]
    order = np.lexsort((-p, ti))
    first = np.r_[True, ti[order][1:] != ti[order][:-1]]
    b_s1 = np.full(n_t, -1, dtype=np.int64)
    b_p = np.zeros(n_t, dtype=np.float32)
    b_s1[ti[order][first]] = si[order][first]
    b_p[ti[order][first]] = p[order][first]
    return b_s1, b_p


def main(b_test, ours_probs, decision):
    ens = json.loads((config.WORK_DIR / decision).read_text())
    s1, t = load_split("test", ["id"])
    nt = np.int64(len(t))
    c = pd.read_parquet(config.WORK_DIR / "test_cands.parquet", columns=["s1", "t"])
    ours = pd.Series(np.load(config.WORK_DIR / ours_probs),
                     index=c["s1"].to_numpy(np.int64) * nt + c["t"].to_numpy(np.int64)).groupby(level=0).max()
    th = pd.read_csv(b_test, sep="\t")
    ka = pd.Index(s1["id"]).get_indexer(th.iloc[:, 0]).astype(np.int64)
    kb = pd.Index(t["id"]).get_indexer(th.iloc[:, 1]).astype(np.int64)
    good = (ka >= 0) & (kb >= 0)
    theirs = pd.Series(th.iloc[:, 2].to_numpy()[good], index=ka[good] * nt + kb[good]).groupby(level=0).max()
    m = pd.concat({"o": ours, "t": theirs}, axis=1)
    del c, th, ours, theirs
    keys = m.index.to_numpy(np.int64)
    si, ti = keys // nt, keys % nt
    o, b = m["o"].to_numpy(np.float32), m["t"].to_numpy(np.float32)
    w = ens["w_ours"]
    p = np.where(np.isnan(o), b, np.where(np.isnan(b), o, w * o + (1 - w) * b)).astype(np.float32)
    keep = apply_rule(si, ti, p, ens)
    ens_link = np.zeros(len(t), dtype=bool)
    ens_link[ti[keep]] = True
    a_s1, a_p = best_per_record(ti, si, o, len(t))
    b_s1, b_p = best_per_record(ti, si, b, len(t))
    a_l, b_l = a_p >= 0.5, b_p >= 0.5
    tt, typ = record_types("test")
    ctry = tt["country"].to_numpy()
    print("per country / record type: records | linked by A alone | B alone | both, same S1 | both, different S1 "
          "| only A | only B | ensemble")
    for cn in ("US", "India", "France"):
        for ty in ("short", "brand", "empty", "normal"):
            mk = (ctry == cn) & (typ == ty)
            if not mk.any():
                continue
            same = a_l & b_l & (a_s1 == b_s1)
            diff = a_l & b_l & (a_s1 != b_s1)
            print(f"  {cn:6s} {ty:6s} {mk.sum():9,} | {a_l[mk].mean():.3f} | {b_l[mk].mean():.3f} | {same[mk].mean():.3f} | "
                  f"{diff[mk].mean():.3f} | {(a_l & ~b_l)[mk].mean():.3f} | {(b_l & ~a_l)[mk].mean():.3f} | {ens_link[mk].mean():.3f}",
                  flush=True)
    for cn in ("France",):
        for ty in ("short", "brand"):
            mk = (ctry == cn) & (typ == ty)
            for who, lnk, other in (("only B", b_l & ~a_l, a_p), ("only A", a_l & ~b_l, b_p)):
                sel = mk & lnk
                if sel.any():
                    q = np.quantile(other[sel], [0.1, 0.5, 0.9]).round(3).tolist()
                    print(f"  {cn} {ty} {who}: {sel.sum():,} records; the other pipeline's best p quantiles {q}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("b_test")
    ap.add_argument("--ours-probs", default="test_probs_stage2_r2.npy")
    ap.add_argument("--decision", default="ensemble_decision.json")
    a = ap.parse_args()
    main(a.b_test, a.ours_probs, a.decision)
