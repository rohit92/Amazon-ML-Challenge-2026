"""Where does the remaining validation loss of the A+B ensemble come from?

S1 entities held out in both pipelines (as compare_ensemble.py), ensemble weight + rule from
ensemble_decision.json. Per S1 the loss is 1 - F0.5 (wrong links to distractor records counted
W_DISTRACTOR times, as on the test set). The loss is attributed by "oracle" fixes, one at a time:
  FP-distractor  wrong links to distractor records (S2/S3 records that match no S1) removed
  FP-other       wrong links to records that belong to another S1 removed
  FN-exclusive   missed true candidates whose record went to another S1 (exclusive assignment) added
  FN-threshold   other missed true candidates (probability below the rule) added
  FN-blocking    true links that are not in the candidate union added
Also by country and by number of true links, the probability ranges involved, and examples.

Usage: python error_analysis.py B_VAL.tsv.gz [--examples 6]
"""
import argparse
import json

import numpy as np
import pandas as pd

import config
from blocking import load_split
from decide import apply_rule, exclusive_best
from evaluate import load_ground_truth_pairs
from train import PARAMS_PATH, distractor_mask

W_DISTRACTOR = 1.9


def f05(tp, npw, nt):
    prec = tp / np.maximum(npw, 1e-9)
    rec = tp / np.maximum(nt, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        f = np.where(tp > 0, 1.25 * prec * rec / (0.25 * prec + rec), 0.0)
    return np.where(nt == 0, (npw == 0).astype(float), f)


def main(b_val, n_ex):
    dec = json.loads(PARAMS_PATH.read_text())
    ens = json.loads((config.WORK_DIR / "ensemble_decision.json").read_text())
    s1, t = load_split("train", ["id", "name", "addr", "country"])
    gt = load_ground_truth_pairs()
    nt = np.int64(len(t))
    lo = dec["train_frac"] + dec["valid_frac"]
    u = np.random.default_rng(config.SEED).random(len(s1))
    th = pd.read_csv(b_val, sep="\t")
    common = pd.Index(s1["id"][(u >= lo) & (u < lo + 0.1)]).intersection(pd.Index(th["s1_id"].unique()))
    s1_ix, t_ix = pd.Index(s1["id"]), pd.Index(t["id"])

    p3 = pd.read_parquet(config.WORK_DIR / "part3_stage2.parquet")
    p3 = p3[s1_ix.take(p3["s1"].to_numpy()).isin(common)]
    ours = pd.Series(p3["q"].to_numpy(), index=p3["s1"].to_numpy(np.int64) * nt + p3["t"].to_numpy(np.int64))
    th = th[th["s1_id"].isin(common)]
    theirs = pd.Series(th["p_final"].to_numpy(), index=s1_ix.get_indexer(th["s1_id"]).astype(np.int64) * nt
                       + t_ix.get_indexer(th["t_id"]).astype(np.int64)).groupby(level=0).max()
    m = pd.concat({"o": ours.groupby(level=0).max(), "t": theirs}, axis=1)
    o, tt = m["o"].to_numpy(), m["t"].to_numpy()
    w = ens["w_ours"]
    p = np.where(np.isnan(o), tt, np.where(np.isnan(tt), o, w * o + (1 - w) * tt)).astype(np.float32)
    keys = m.index.to_numpy(np.int64)
    si, ti = keys // nt, keys % nt
    keep = apply_rule(si, ti, p, ens)
    top = exclusive_best(si, ti, p)

    gtc = gt[gt["s1_id"].isin(common)]
    gkeys = s1_ix.get_indexer(gtc["s1_id"]).astype(np.int64) * nt + t_ix.get_indexer(gtc["t_id"]).astype(np.int64)
    y = np.isin(keys, gkeys)
    dist = distractor_mask(t, gt)[ti]
    blocked = ~np.isin(gkeys, keys)                       # true links missing from the candidate union

    ids = pd.Index(common)
    g = ids.get_indexer(s1["id"].to_numpy()[si])
    n = len(ids)
    cnt = lambda mask: np.bincount(g[mask], minlength=n).astype(float)
    tp = cnt(keep & y)
    fp_d, fp_o = cnt(keep & ~y & dist), cnt(keep & ~y & ~dist)
    fn_x, fn_t = cnt(~keep & y & ~top), cnt(~keep & y & top)
    fn_b = np.bincount(ids.get_indexer(gtc["s1_id"])[blocked], minlength=n).astype(float)
    n_true = gtc.groupby("s1_id").size().reindex(ids, fill_value=0).to_numpy().astype(float)
    npw = tp + W_DISTRACTOR * fp_d + fp_o
    f = f05(tp, npw, n_true)
    fixes = {
        "FP-distractor": f05(tp, tp + fp_o, n_true),
        "FP-other": f05(tp, tp + W_DISTRACTOR * fp_d, n_true),
        "FN-exclusive": f05(tp + fn_x, npw + fn_x, n_true),
        "FN-threshold": f05(tp + fn_t, npw + fn_t, n_true),
        "FN-blocking": f05(tp + fn_b, npw + fn_b, n_true),
    }
    print(f"common S1 {n:,}, union pairs {len(p):,}, rule {ens}")
    print(f"weighted macro F0.5 {f.mean():.5f}  -> total loss {1 - f.mean():.5f} over {(f < 1).sum():,} S1 with F < 1")
    print("\nloss removed by each oracle fix (share of total loss):")
    for k, v in fixes.items():
        print(f"  {k:14s} +{(v - f).mean():.5f}  ({(v - f).mean() / (1 - f.mean()):.0%})   S1 affected {(v > f).sum():,}")
    print("\npair counts: TP {:,.0f} | FP-distractor {:,.0f} | FP-other {:,.0f} | FN-exclusive {:,.0f} | FN-threshold {:,.0f} "
          "| FN-blocking {:,.0f}".format(tp.sum(), fp_d.sum(), fp_o.sum(), fn_x.sum(), fn_t.sum(), fn_b.sum()))

    ctry = s1.set_index("id")["country"].astype(str).reindex(ids).to_numpy()
    bucket = np.where(n_true == 0, "0", np.where(n_true == 1, "1", np.where(n_true == 2, "2", "3+")))
    print("\nby country / by number of true links:  S1 share | loss contribution (to the overall mean)")
    for name, lab in (("country", ctry), ("true links", bucket)):
        for v in sorted(set(lab)):
            mk = lab == v
            print(f"  {name}={v:6s} {mk.mean():6.1%} | {(1 - f[mk]).sum() / n:.5f}  (F within {f[mk].mean():.5f})")

    q = [0.1, 0.25, 0.5, 0.75, 0.9]
    for name, mk in (("FP-distractor", keep & ~y & dist), ("FP-other", keep & ~y & ~dist),
                     ("FN-threshold", ~keep & y & top), ("FN-exclusive", ~keep & y & ~top)):
        if mk.any():
            print(f"  p quantiles {name:13s}: {np.round(np.quantile(p[mk], q), 3).tolist()}  (n={mk.sum():,})")

    rec = lambda df, i: f"{df['name'].iat[i]} | {df['addr'].iat[i]}"
    rng = np.random.default_rng(0)
    for name, mk in (("FP-distractor", keep & ~y & dist), ("FP-other", keep & ~y & ~dist),
                     ("FN-threshold", ~keep & y & top), ("FN-exclusive", ~keep & y & ~top)):
        idx = np.flatnonzero(mk)
        print(f"\n=== examples: {name} ===")
        for j in rng.choice(idx, min(n_ex, len(idx)), replace=False):
            a = si[j]
            print(f"S1 [{s1['country'].iat[a]}] {rec(s1, a)}")
            print(f"   pair p={p[j]:.3f} (A {o[j]:.3f} / B {tt[j]:.3f}) -> {rec(t, ti[j])}")
            for k in np.flatnonzero((si == a) & (keep | y)):
                if k != j:
                    tag = ("TRUE " if y[k] else "wrong") + (" kept" if keep[k] else " miss")
                    print(f"     other {tag} p={p[k]:.3f} -> {rec(t, ti[k])}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("b_val")
    ap.add_argument("--examples", type=int, default=6)
    a = ap.parse_args()
    main(a.b_val, a.examples)
