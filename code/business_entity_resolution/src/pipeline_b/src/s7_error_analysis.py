"""Stage 7 (analysis): where does validation F0.5 get lost, and which decision rule is best?

Re-scores the held-out 'mva' S1 fold with the saved matcher, then:
  * applies the decision rule chosen by s5 (thresholds.json)
  * decomposes the F0.5 loss by error type (false merges on singletons, missed entities,
    partial lists) and by cause (blocking miss / lost in assignment / below threshold)
  * prints concrete false-positive and false-negative examples
"""
import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from common import apply_rule, assign_best, log, per_entity_f, wpath


def main():
    d = np.load(wpath("train_pairs.npz"))
    is_val = d["is_val"].astype(bool)
    a, b, y = d["a"][is_val], d["b"][is_val], d["y"][is_val]
    X = np.load(wpath("train_X.npy"), mmap_mode="r")
    Xv = np.asarray(X[np.where(is_val)[0]], dtype=np.float32)
    bst = lgb.Booster(model_file=wpath("matcher.txt"))
    p = bst.predict(Xv)
    np.savez(wpath("val_scores.npz"), a=a, b=b, y=y, p=p.astype(np.float32))
    del Xv

    sp = np.load(wpath("train_split.npz"))
    gt = np.load(wpath("train_gt.npz"))
    ev = np.sort(sp["mva"])
    gm = np.isin(gt["a"], ev)
    n_true = np.bincount(np.searchsorted(ev, gt["a"][gm]), minlength=len(ev))
    th = json.load(open(wpath("thresholds.json")))

    idx = assign_best(a, b, p)
    sA = apply_rule(a, b, p, th, idx=idx)
    fA, PA, TPA = per_entity_f(ev, n_true, a[sA], y[sA])
    log(f"rule {th}: val F0.5 {fA.mean():.5f}")

    # ---------------- loss decomposition
    G = n_true
    loss = 1 - fA
    N = len(ev)
    cats = {
        "singleton given a false match": (G == 0) & (PA > 0),
        "has matches, predicted none": (G > 0) & (PA == 0),
        "partial (some FP and/or FN)": (G > 0) & (PA > 0) & (fA < 1),
    }
    log(f"LOSS DECOMPOSITION (total loss {loss.mean():.5f} over {N:,} S1):")
    for k, m in cats.items():
        log(f"  {k}: {m.sum():,} S1, loss {loss[m].sum() / N:.5f}")
    log(f"  singletons: {(G == 0).sum():,} | correctly empty {((G == 0) & (PA == 0)).sum():,}")

    tot_true = int(G.sum())
    in_cand = int(y.sum())
    sel = np.zeros(len(a), bool)
    sel[sA] = True
    kept = np.zeros(len(a), bool)
    kept[idx] = True
    log(f"TRUE PAIRS {tot_true:,}: missed by blocking {tot_true - in_cand:,} | "
        f"lost in assignment {int(((y == 1) & ~kept).sum()):,} | "
        f"below threshold {int(((y == 1) & kept & ~sel).sum()):,} | found {int((y[sA] == 1).sum()):,}")
    owner = np.full(int(max(a.max(), b.max(), gt["b"].max())) + 1, -1, np.int64)
    owner[gt["b"]] = gt["a"]
    fp = sA[y[sA] == 0]
    dec = owner[b[fp]] < 0
    log(f"FALSE POSITIVES {len(fp):,}: b is an unmatched decoy {int(dec.sum()):,} | "
        f"b belongs to another S1 {int((~dec).sum()):,}")

    recs = pd.read_pickle(wpath("train_recs.pkl"))
    cols = ["entity_id", "name_n", "addr_n"]
    R = recs[cols]
    ctry = recs.country.astype(str).values[ev]
    for c in sorted(set(ctry)):
        m = ctry == c
        log(f"  [{c}] val F0.5 {fA[m].mean():.5f} (n={m.sum():,})")

    def show(i, j, tag, pv):
        ra, rb = R.iloc[i], R.iloc[j]
        print(f"--- {tag} p={pv:.3f}\n    S1 {ra.entity_id} | {ra.name_n} | {ra.addr_n}\n"
              f"    {rb.entity_id} | {rb.name_n} | {rb.addr_n}")

    rng = np.random.default_rng(0)
    print("\n===== FALSE POSITIVES (random 15) =====")
    for t in rng.choice(fp, min(15, len(fp)), replace=False):
        own = owner[b[t]]
        extra = f" (true owner {R.iloc[own].entity_id}: {R.iloc[own].name_n} | {R.iloc[own].addr_n})" if own >= 0 else " (decoy)"
        show(a[t], b[t], "FP" + extra, p[t])
    fn = np.where((y == 1) & ~sel)[0]
    print("\n===== FALSE NEGATIVES in candidates (random 15) =====")
    for t in rng.choice(fn, min(15, len(fn)), replace=False):
        show(a[t], b[t], "FN" + ("" if kept[t] else " (lost in assignment)"), p[t])
    cand_keys = set((a[y == 1] * len(recs) + b[y == 1]).tolist())
    ga, gb = gt["a"][gm], gt["b"][gm]
    miss = [i for i in range(len(ga)) if ga[i] * len(recs) + gb[i] not in cand_keys]
    print("\n===== BLOCKING MISSES (random 10) =====")
    for i in rng.choice(miss, min(10, len(miss)), replace=False) if miss else []:
        show(ga[i], gb[i], "MISS", float("nan"))


if __name__ == "__main__":
    main()
