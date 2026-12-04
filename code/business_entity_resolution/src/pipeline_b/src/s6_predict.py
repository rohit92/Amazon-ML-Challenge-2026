"""Stage 6: score test candidates, apply the tuned decision rule, write both TSVs.

Writes BER_OUT/matching_results.tsv and BER_OUT/candidate_pairs.tsv with one row per
test S1 entity (empty list when nothing is matched / no candidates). candidate_pairs
is exactly the set scored by the matcher, so matches are always a subset of it.
"""
import argparse
import json
import os

import lightgbm as lgb
import numpy as np
import pandas as pd

from common import OUT, P_LO, apply_rule, log, wpath
from s4_features import compute_features


def write_lists(path, col, s1_order, ids, a, b):
    df = pd.DataFrame({"a": a, "bid": ids[b]})
    g = df.groupby("a", sort=False)["bid"].agg(",".join)
    vals = g.reindex(s1_order).fillna("").values
    out = pd.DataFrame({"source1_entity_id": ids[s1_order], col: vals})
    out.to_csv(path, sep="\t", index=False, encoding="utf-8")
    log(f"wrote {path}: {len(out):,} rows, {(vals != '').mean():.4f} non-empty")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t-top", type=float, default=None, help="override tuned threshold")
    ap.add_argument("--t-other", type=float, default=None, help="override tuned threshold")
    ap.add_argument("--rule", choices=["thr", "ef"], default=None, help="override decision rule")
    args = ap.parse_args()

    recs = pd.read_pickle(wpath("test_recs.pkl"))
    C = dict(np.load(wpath("test_cands.npz")))
    C["a"], C["b"] = C["a"].astype(np.int64), C["b"].astype(np.int64)
    A, B = C["a"], C["b"]
    log(f"test pairs: {len(A):,}")
    X = compute_features(recs, C, A, B, C["cos"], C["rank_f"], C["rank_r"])
    names = json.load(open(wpath("feature_names.json")))
    X = X[names]
    bst = lgb.Booster(model_file=wpath("matcher.txt"))
    p = bst.predict(X.values, num_threads=os.cpu_count())
    r = np.where(p >= P_LO)[0]
    np.savez(wpath("test_s2.npz"), r=r, X=X.values[r].astype(np.float16), p=p.astype(np.float32))
    log(f"saved {len(r):,} pairs with p >= {P_LO} for stage 2")
    del X
    th = json.load(open(wpath("thresholds.json")))
    if args.rule:
        th["rule"] = args.rule
    if args.t_top is not None:
        th["t_top"] = args.t_top
    if args.t_other is not None:
        th["t_other"] = args.t_other
    log(f"decision rule: {th}")
    s = apply_rule(A, B, p, th)
    np.savez(wpath("test_scores.npz"), p=p.astype(np.float32), sel=s)

    ids = recs.entity_id.values
    s1_order = np.where(recs.src.values == 1)[0]
    os.makedirs(OUT, exist_ok=True)
    write_lists(os.path.join(OUT, "matching_results.tsv"), "matched_entity_ids",
                s1_order, ids, A[s], B[s])
    write_lists(os.path.join(OUT, "candidate_pairs.tsv"), "candidate_entity_ids",
                s1_order, ids, A, B)
    cnt = pd.Series(np.bincount(A[s], minlength=len(recs))[s1_order])
    ctry = recs.country.astype(str).values[s1_order]
    for c in sorted(set(ctry)):
        m = ctry == c
        log(f"  [{c}] S1={m.sum():,} predicted non-empty {(cnt[m] > 0).mean():.3f} "
            f"mean matches {cnt[m].mean():.2f}")
    print(f"\n==== VALIDATION F0.5 (stage 1) = {th['val_f05']:.5f} | rule={th['rule']} "
          f"| rounds={th.get('best_iter')} ====", flush=True)


if __name__ == "__main__":
    main()
