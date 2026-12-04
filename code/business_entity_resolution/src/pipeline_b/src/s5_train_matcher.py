"""Stage 5: train the LightGBM pair classifier and tune the decision rule for macro F0.5.

Decision rule (tuned on the held-out 'mva' S1 fold):
  1. assignment: each S2/S3 record goes only to its highest-probability S1
  2. an S1's best candidate is accepted if p >= t_top, the others if p >= t_other
Validation F0.5 is computed exactly like the leaderboard: per S1 over ALL held-out S1
entities (including singletons and S1s with no candidates), then averaged.
"""
import argparse
import json

import lightgbm as lgb
import numpy as np

import pandas as pd

from common import (apply_rule, assign_best, eval_metrics, log, macro_f05, print_table,
                    select_expected_f, select_pairs, top_flags, wpath)


def tune(a, b, p, y, eval_s1, n_true):
    idx = assign_best(a, b, p)
    top = top_flags(a, p, idx)
    best = (-1, None, None)
    grid = np.round(np.arange(0.10, 0.96, 0.05), 2)
    for tt in grid:
        for to in grid:
            if to < tt:
                continue
            s = select_pairs(a, b, p, tt, to, idx=idx, top=top)
            f = macro_f05(eval_s1, n_true, a[s], y[s])
            if f > best[0]:
                best = (f, float(tt), float(to))
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=1500)
    ap.add_argument("--lr", type=float, default=0.08)
    ap.add_argument("--leaves", type=int, default=255)
    args = ap.parse_args()

    X = np.load(wpath("train_X.npy")).astype(np.float32)
    d = np.load(wpath("train_pairs.npz"))
    a, b, y, is_val = d["a"], d["b"], d["y"], d["is_val"].astype(bool)
    names = json.load(open(wpath("feature_names.json")))
    sp = np.load(wpath("train_split.npz"))
    gt = np.load(wpath("train_gt.npz"))
    eval_s1 = np.sort(sp["mva"])
    n_true = np.bincount(np.searchsorted(eval_s1, gt["a"][np.isin(gt["a"], eval_s1)]),
                         minlength=len(eval_s1))
    log(f"train rows {(~is_val).sum():,} | val rows {is_val.sum():,} | features {len(names)}")

    params = dict(objective="binary", learning_rate=args.lr, num_leaves=args.leaves,
                  min_data_in_leaf=200, feature_fraction=0.8, bagging_fraction=0.8,
                  bagging_freq=1, lambda_l2=1.0, max_bin=255, verbose=-1, seed=0,
                  num_threads=0)
    dtr = lgb.Dataset(X[~is_val], y[~is_val], feature_name=names, free_raw_data=True)
    dva = lgb.Dataset(X[is_val], y[is_val], reference=dtr)
    bst = lgb.train(params, dtr, num_boost_round=args.rounds, valid_sets=[dva],
                    valid_names=["val"],
                    callbacks=[lgb.early_stopping(50), lgb.log_evaluation(100)])
    bi = bst.best_iteration or args.rounds
    bst.save_model(wpath("matcher.txt"), num_iteration=bi)

    av, bv, yv = a[is_val], b[is_val], y[is_val]
    p = bst.predict(X[is_val], num_iteration=bi)
    ceil = macro_f05(eval_s1, n_true, av[yv == 1], yv[yv == 1])
    log(f"VAL blocking ceiling F0.5 (perfect matcher): {ceil:.4f}")
    for t in (0.5,):
        s = np.where(p >= t)[0]
        log(f"VAL F0.5 plain threshold {t}: {macro_f05(eval_s1, n_true, av[s], yv[s]):.4f}")
    f, tt, to = tune(av, bv, p, yv, eval_s1, n_true)
    log(f"VAL F0.5 tuned (assignment + t_top={tt}, t_other={to}): {f:.5f}")
    th = {"rule": "thr", "t_top": tt, "t_other": to, "val_f05": f, "best_iter": bi,
          "lam": None, "pmin": None}
    idx = assign_best(av, bv, p)
    for pmin in (0.0, 0.2):
        for lam in (0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.4, 1.7):
            s = select_expected_f(av, bv, p, lam=lam, pmin=pmin, idx=idx)
            fe = macro_f05(eval_s1, n_true, av[s], yv[s])
            log(f"  expected-F rule lam={lam} pmin={pmin}: {fe:.5f}")
            if fe > th["val_f05"]:
                th.update(rule="ef", lam=lam, pmin=pmin, val_f05=fe)
    log(f"VAL F0.5 BEST RULE: {th['rule']} -> {th['val_f05']:.5f}")
    json.dump(th, open(wpath("thresholds.json"), "w"), indent=1)

    imp = sorted(zip(bst.feature_importance("gain"), names), reverse=True)[:25]
    log("top features: " + ", ".join(f"{n}:{g:.0f}" for g, n in imp))

    ctry = pd.read_pickle(wpath("train_recs.pkl"))["country"].astype(str).values[eval_s1]
    s = apply_rule(av, bv, p, th)
    pos = yv == 1
    txt = print_table("VALIDATION RESULTS (held-out train S1 fold, leaderboard formula)", {
        "Stage 1": eval_metrics(eval_s1, n_true, av[s], yv[s], ctry),
        "Perfect matcher": eval_metrics(eval_s1, n_true, av[pos], yv[pos], ctry)})
    open(wpath("results_stage1.txt"), "w").write(txt)


if __name__ == "__main__":
    main()
