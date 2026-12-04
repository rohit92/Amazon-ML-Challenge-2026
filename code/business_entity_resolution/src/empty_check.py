"""Empty-address S2/S3 records. In train 97.7% of them are true copies of some S1 (distractors
always have an address), yet they dominate the missed true links on validation. How does the
A+B ensemble treat them?

  val  (S1 held out in both pipelines, labels): true links / misses / wrong links by record type
  test (no labels): share of empty-address records that get linked, and for the unlinked ones how
       strong and how dominant their best S1 candidate is (best p, best / sum over S1s, 2nd best p)

Usage: python empty_check.py B_VAL.tsv.gz B_TEST.tsv.gz [--ours-probs test_probs_stage2_r2.npy]
"""
import argparse
import json

import numpy as np
import pandas as pd

import config
from blocking import load_split
from decide import apply_rule
from evaluate import load_ground_truth_pairs
from train import PARAMS_PATH


def union(ours: pd.Series, theirs: pd.Series, w: float, trec, nt, ens):
    m = pd.concat({"o": ours, "t": theirs}, axis=1)
    o, tt = m["o"].to_numpy(), m["t"].to_numpy()
    keys = m.index.to_numpy(np.int64)
    if ens.get("w_empty", w) != w:
        empty = (trec["addr"].fillna("").str.strip() == "").to_numpy()[keys % nt]
        w = np.where(empty, ens["w_empty"], w)
    p = np.where(np.isnan(o), tt, np.where(np.isnan(tt), o, w * o + (1 - w) * tt)).astype(np.float32)
    return keys, p


def t_side(ti, p, keep, n_t):
    """Per S2/S3 record: linked?, best p, sum p, second-best p over its S1 candidates."""
    order = np.lexsort((-p, ti))
    g, ps = ti[order], p[order]
    start = np.r_[0, np.flatnonzero(g[1:] != g[:-1]) + 1]
    sizes = np.diff(np.r_[start, len(g)])
    rec = g[start]
    best = np.full(n_t, np.nan, np.float32)
    ssum = np.full(n_t, np.nan, np.float32)
    second = np.full(n_t, np.nan, np.float32)
    best[rec] = ps[start]
    ssum[rec] = np.add.reduceat(ps, start)
    second[rec] = np.where(sizes > 1, ps[np.minimum(start + 1, len(ps) - 1)], 0.0)
    linked = np.zeros(n_t, dtype=bool)
    linked[ti[keep]] = True
    return linked, best, ssum, second


def val_part(b_val, w, ens, ours_file="part3_stage2.parquet"):
    dec = json.loads(PARAMS_PATH.read_text())
    s1, t = load_split("train", ["id", "addr"])
    gt = load_ground_truth_pairs()
    nt = np.int64(len(t))
    lo = dec["train_frac"] + dec["valid_frac"]
    u = np.random.default_rng(config.SEED).random(len(s1))
    th = pd.read_csv(b_val, sep="\t")
    common = pd.Index(s1["id"][(u >= lo) & (u < lo + 0.1)]).intersection(pd.Index(th["s1_id"].unique()))
    s1_ix, t_ix = pd.Index(s1["id"]), pd.Index(t["id"])
    p3 = pd.read_parquet(config.WORK_DIR / ours_file)
    p3 = p3[s1_ix.take(p3["s1"].to_numpy()).isin(common)]
    ours = pd.Series(p3["q"].to_numpy(), index=p3["s1"].to_numpy(np.int64) * nt + p3["t"].to_numpy(np.int64))
    th = th[th["s1_id"].isin(common)]
    theirs = pd.Series(th["p_final"].to_numpy(), index=s1_ix.get_indexer(th["s1_id"]).astype(np.int64) * nt
                       + t_ix.get_indexer(th["t_id"]).astype(np.int64)).groupby(level=0).max()
    keys, p = union(ours.groupby(level=0).max(), theirs, w, t, nt, ens)
    si, ti = keys // nt, keys % nt
    keep = apply_rule(si, ti, p, ens)
    gtc = gt[gt["s1_id"].isin(common)]
    gkeys = s1_ix.get_indexer(gtc["s1_id"]).astype(np.int64) * nt + t_ix.get_indexer(gtc["t_id"]).astype(np.int64)
    y = np.isin(keys, gkeys)
    empty_t = (t["addr"].fillna("").str.strip() == "").to_numpy()
    g_empty = empty_t[t_ix.get_indexer(gtc["t_id"])]
    in_union = np.isin(gkeys, keys)
    found = np.isin(gkeys, keys[keep])
    print("=== VALIDATION (common S1) ===")
    for name, mk in (("empty addr", g_empty), ("with addr", ~g_empty)):
        e = empty_t[ti]
        pm = e if name == "empty addr" else ~e
        print(f"  {name:10s}: true links {mk.sum():,} | found {found[mk].mean():.3f} | in union but missed "
              f"{(in_union & ~found)[mk].sum():,} | not in union {(~in_union)[mk].sum():,} | wrong links kept "
              f"{(keep & ~y & pm).sum():,}")
    e = empty_t[ti]
    mk = e & y & ~keep
    print(f"  missed empty-addr true links: p quantiles {np.round(np.quantile(p[mk], [.1, .25, .5, .75, .9]), 3).tolist()}")
    mk = e & ~y
    print(f"  wrong empty-addr pairs in union {mk.sum():,}: p quantiles "
          f"{np.round(np.quantile(p[mk], [.5, .9, .99, .999]), 3).tolist()}")


def test_part(b_test, ours_probs, w, ens):
    s1, t = load_split("test", ["id", "addr", "country"])
    nt = np.int64(len(t))
    c = pd.read_parquet(config.WORK_DIR / "test_cands.parquet", columns=["s1", "t"])
    po = np.load(config.WORK_DIR / ours_probs)
    ours = pd.Series(po, index=c["s1"].to_numpy(np.int64) * nt + c["t"].to_numpy(np.int64)).groupby(level=0).max()
    th = pd.read_csv(b_test, sep="\t")
    ka = pd.Index(s1["id"]).get_indexer(th.iloc[:, 0]).astype(np.int64)
    kb = pd.Index(t["id"]).get_indexer(th.iloc[:, 1]).astype(np.int64)
    good = (ka >= 0) & (kb >= 0)
    theirs = pd.Series(th.iloc[:, 2].to_numpy()[good], index=ka[good] * nt + kb[good]).groupby(level=0).max()
    keys, p = union(ours, theirs, w, t, nt, ens)
    si, ti = keys // nt, keys % nt
    keep = apply_rule(si, ti, p, ens)
    linked, best, ssum, second = t_side(ti, p, keep, len(t))
    empty_t = (t["addr"].fillna("").str.strip() == "").to_numpy()
    has = ~np.isnan(best)
    ctry = t["country"].astype(str).to_numpy()
    print(f"\n=== TEST ({len(t):,} S2/S3 records, {keep.sum():,} links) ===")
    for cn in ("US", "India", "France"):
        for name, mk in (("empty addr", empty_t), ("with addr", ~empty_t)):
            m = mk & (ctry == cn)
            print(f"  {cn:6s} {name:10s}: records {m.sum():,} | with a candidate {has[m].mean():.3f} | linked {linked[m].mean():.3f}")
    m = empty_t & has & ~linked
    print(f"\n  empty-addr records with candidates but NOT linked: {m.sum():,}")
    print(f"    best p quantiles      {np.round(np.nanquantile(best[m], [.1, .25, .5, .75, .9]), 3).tolist()}")
    print(f"    best/sum quantiles    {np.round(np.nanquantile(best[m] / np.maximum(ssum[m], 1e-6), [.1, .25, .5, .75, .9]), 3).tolist()}")
    print(f"    second p quantiles    {np.round(np.nanquantile(second[m], [.1, .25, .5, .75, .9]), 3).tolist()}")
    for b0 in (0.05, 0.1, 0.2, 0.3):
        for dom in (0.8, 0.9):
            k = m & (best >= b0) & (best / np.maximum(ssum, 1e-6) >= dom)
            print(f"    best >= {b0:.2f} and best/sum >= {dom}: {k.sum():,}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("b_val")
    ap.add_argument("b_test")
    ap.add_argument("--ours-probs", default="test_probs_stage2_r2.npy")
    ap.add_argument("--ours", default="part3_stage2.parquet", help="our part-3 stage-2 predictions (WORK_DIR)")
    ap.add_argument("--decision", default="ensemble_decision.json")
    a = ap.parse_args()
    ens = json.loads((config.WORK_DIR / a.decision).read_text())
    val_part(a.b_val, ens["w_ours"], ens, a.ours)
    test_part(a.b_test, a.ours_probs, ens["w_ours"], ens)
