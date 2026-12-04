"""Eyeball check of the France-only logit shift (country_check.py): random France links that the
shift ADDS, next to random France links the unshifted ensemble keeps just above its threshold.
If the added links look like true copies (same business, noisy name / address) the shift is right.

Usage: python peek_france.py B_TEST.tsv.gz [--delta 1.0] [--n 25]
"""
import argparse
import json

import numpy as np
import pandas as pd

import config
from blocking import load_split
from country_check import shift
from decide import apply_rule
from empty_check import union


def main(b_test, delta, n):
    ens = json.loads((config.WORK_DIR / "ensemble_decision.json").read_text())
    s1, t = load_split("test", ["id", "name", "addr", "country"])
    nt = np.int64(len(t))
    c = pd.read_parquet(config.WORK_DIR / "test_cands.parquet", columns=["s1", "t"])
    po = np.load(config.WORK_DIR / "test_probs_stage2_r2.npy")
    ours = pd.Series(po, index=c["s1"].to_numpy(np.int64) * nt + c["t"].to_numpy(np.int64)).groupby(level=0).max()
    th = pd.read_csv(b_test, sep="\t")
    ka = pd.Index(s1["id"]).get_indexer(th.iloc[:, 0]).astype(np.int64)
    kb = pd.Index(t["id"]).get_indexer(th.iloc[:, 1]).astype(np.int64)
    good = (ka >= 0) & (kb >= 0)
    theirs = pd.Series(th.iloc[:, 2].to_numpy()[good], index=ka[good] * nt + kb[good]).groupby(level=0).max()
    keys, p = union(ours, theirs, ens["w_ours"], t, nt, ens)
    si, ti = keys // nt, keys % nt
    fr = s1["country"].astype(str).to_numpy()[si] == "France"
    si, ti, p = si[fr], ti[fr], p[fr]
    k0 = apply_rule(si, ti, p, ens)
    k1 = apply_rule(si, ti, shift(p, delta), ens)
    rng = np.random.default_rng(7)
    rec = lambda df, i: f"{df['name'].iat[i]} | {df['addr'].iat[i]}"
    for title, mask in ((f"ADDED by delta {delta}", k1 & ~k0), (f"REMOVED by delta {delta}", k0 & ~k1),
                        ("KEPT without shift, p in [0.625, 0.8) (reference)", k0 & (p >= 0.625) & (p < 0.8))):
        idx = np.flatnonzero(mask)
        print(f"\n=== {title}: {len(idx):,} pairs ===")
        for j in rng.choice(idx, min(n, len(idx)), replace=False):
            print(f"p={p[j]:.3f}  S1: {rec(s1, si[j])}\n          T : {rec(t, ti[j])}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("b_test")
    ap.add_argument("--delta", type=float, default=1.0)
    ap.add_argument("--n", type=int, default=25)
    a = ap.parse_args()
    main(a.b_test, a.delta, a.n)
