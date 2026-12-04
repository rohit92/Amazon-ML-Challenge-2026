"""Stage 8 (v4): second-pass re-scoring with cluster-consistency and cross-encoder features.

Stage-1 LightGBM probabilities p1 are known for every candidate. For the plausible pairs
(p1 >= P_LO = 0.01) we add:
  * probability context: rank of p1 inside the S1's list, gap to the best, sum of p1
    (expected cluster size), number of confident candidates
  * cluster agreement (clu_*): this S2/S3 record vs the S1's other top-3 confident
    candidates (p1 >= 0.5): address / name similarity, same house number, whether that
    cluster agrees with the S1's own house number, their p1 (max and mean)
  * cross-encoder (s9): probability, logit, gap to the best CE score among the S1's
    re-scored candidates, rank, sum
A LightGBM re-scorer is trained on the held-out 'mva' fold (p1 there is out-of-sample, as
on test) with 2-fold CV by S1; the out-of-fold probabilities are used to tune the decision
rule and to report validation F0.5. A final model on all 'mva' rows scores the test set.
Test outputs are overwritten only if validation F0.5 improves over stage 1.
"""
import argparse
import json
import os
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process

from common import (OUT, P_LO, apply_rule, assign_best, eval_metrics, log, macro_f05,
                    print_table, select_expected_f, select_pairs, top_flags, wpath)

PARAMS2 = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_data_in_leaf=100,
               feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
               verbose=-1, seed=1, num_threads=0)


def cluster_features(recs, a, b, p, R):
    """a, b, p: ALL candidate pairs (so each S1's list is complete); R: rows to featurise."""
    n = len(a)
    o = np.lexsort((-p, a))
    ao, po = a[o], p[o]
    start = np.ones(n, bool)
    start[1:] = ao[1:] != ao[:-1]
    st = np.where(start)[0]
    gid_o = np.cumsum(start) - 1
    gsize = np.diff(np.r_[st, n])
    rank = np.empty(n, np.int32)
    rank[o] = np.arange(n) - st[gid_o]
    g = np.empty(n, np.int64)
    g[o] = gid_o
    first = po[st]
    second = np.where(gsize > 1, po[np.minimum(st + 1, n - 1)], 0.0)
    psum = np.add.reduceat(po, st)
    nconf = np.add.reduceat((po >= 0.5).astype(np.float64), st)

    gr = g[R]
    F = {
        "p1": p[R], "p1_rank": rank[R].astype(np.float32),
        "p1_m_amax": p[R] - first[gr],
        "p_other_max": np.where(rank[R] == 0, second[gr], first[gr]),
        "a_psum": psum[gr], "a_nconf": nconf[gr], "a_ncand_all": gsize[gr].astype(np.float32),
    }
    T = np.where((rank < 3) & (p >= 0.5))[0]
    T = T[np.argsort(a[T], kind="stable")]
    Ta = a[T]
    aR, bR = a[R], b[R]
    lo = np.searchsorted(Ta, aR, "left")
    cnt = np.searchsorted(Ta, aR, "right") - lo
    rep = np.repeat(np.arange(len(R)), cnt)
    off = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    tj = T[np.repeat(lo, cnt) + off]
    bb, cc = bR[rep], b[tj]
    keep = bb != cc
    rep, bb, cc, tj = rep[keep], bb[keep], cc[keep], tj[keep]
    aa = aR[rep]
    S = {}
    for nm, col, sc in (("addr_tset", "addr_n", fuzz.token_set_ratio),
                        ("addr_ratio", "addr_n", fuzz.ratio),
                        ("core_tset", "name_core", fuzz.token_set_ratio),
                        ("cmp_ratio", "name_cmp", fuzz.ratio)):
        v = recs[col].values
        S[nm] = process.cpdist(v[bb], v[cc], scorer=sc, workers=-1).astype(np.float32)
    n1 = recs.n1.values
    S["n1_eq"] = ((n1[bb] >= 0) & (n1[bb] == n1[cc])).astype(np.float32)
    S["n1_both"] = ((n1[bb] >= 0) & (n1[cc] >= 0)).astype(np.float32)
    S["c_n1_eq_a"] = ((n1[aa] >= 0) & (n1[aa] == n1[cc])).astype(np.float32)
    S["c_p"] = p[tj].astype(np.float32)
    S["c_addr_empty"] = (recs.addr_len.values[cc] == 0).astype(np.float32)
    df = pd.DataFrame(S)
    df["rep"] = rep
    agg = df.groupby("rep").agg(["max", "mean"])
    agg.columns = [f"clu_{x}_{y}" for x, y in agg.columns]
    agg = agg.reindex(np.arange(len(R)))
    for c in agg.columns:
        F[c] = agg[c].values.astype(np.float32)
    F["clu_n"] = np.bincount(rep, minlength=len(R)).astype(np.float32)
    return pd.DataFrame(F).astype(np.float32)


def ce_features(a, R, ce):
    """Cross-encoder probability plus its context inside the S1's re-scored candidates."""
    df = pd.DataFrame({"a": a[R], "ce": ce.astype(np.float32)})
    g = df.groupby("a", sort=False)["ce"]
    return pd.DataFrame({
        "ce": df.ce.values,
        "ce_logit": np.log(np.clip(df.ce.values, 1e-6, 1 - 1e-6) / np.clip(1 - df.ce.values, 1e-6, 1)),
        "ce_m_amax": (df.ce - g.transform("max")).values,
        "ce_rank_a": g.rank(ascending=False, method="first").values,
        "ce_a_sum": g.transform("sum").values,
    }).astype(np.float32)


def build(recs, a, b, p, X1r, R, names1, ce=None):
    Fc = cluster_features(recs, a, b, p, R)
    if ce is not None:
        Fc = pd.concat([Fc, ce_features(a, R, ce)], axis=1)
    X2 = np.hstack([np.asarray(X1r, np.float32), Fc.values])
    return X2, names1 + list(Fc.columns)


def val_stage1():
    """Validation-fold pairs with stage-1 probabilities and the re-score subset R."""
    d = np.load(wpath("train_pairs.npz"))
    vi = np.where(d["is_val"].astype(bool))[0]
    a, b, y = d["a"][vi], d["b"][vi], d["y"][vi]
    X1 = np.asarray(np.load(wpath("train_X.npy"), mmap_mode="r")[vi], np.float32)
    p1 = lgb.Booster(model_file=wpath("matcher.txt")).predict(X1)
    R = np.where(p1 >= P_LO)[0]
    return a, b, y, X1, p1, R


def load_ce(name, n_r):
    if not os.path.exists(wpath(name)):
        return None
    ce = np.load(wpath(name))
    ce = ce[:, 0] if ce.ndim == 2 else ce
    if len(ce) != n_r:
        log(f"WARNING {name} has {len(ce):,} rows, expected {n_r:,}; ignoring it")
        return None
    return ce


def eval_setup(a):
    """Held-out S1 list, true-match counts and the fixed 2-fold split used for OOF."""
    sp = np.load(wpath("train_split.npz"))
    gt = np.load(wpath("train_gt.npz"))
    ev = np.sort(sp["mva"])
    n_true = np.bincount(np.searchsorted(ev, gt["a"][np.isin(gt["a"], ev)]), minlength=len(ev))
    fold_s1 = np.random.default_rng(7).integers(0, 2, len(ev))
    return ev, n_true, fold_s1


def oof_stage2(X2, yR, aR, names2, ev, fold_s1, rounds=3000):
    """Out-of-fold stage-2 probabilities (2-fold CV by S1)."""
    fold = fold_s1[np.searchsorted(ev, aR)]
    p2 = np.empty(len(yR))
    iters = []
    for k in (0, 1):
        tr, te = fold != k, fold == k
        m = lgb.train(PARAMS2, lgb.Dataset(X2[tr], yR[tr], feature_name=names2),
                      num_boost_round=rounds,
                      valid_sets=[lgb.Dataset(X2[te], yR[te], feature_name=names2)],
                      callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(200)])
        bi = m.best_iteration or rounds
        p2[te] = m.predict(X2[te], num_iteration=bi)
        iters.append(bi)
        log(f"  fold {k}: best_iter {bi}")
    return p2, iters


def tune_rule(a, b, p, y, ev, n_true):
    idx = assign_best(a, b, p)
    top = top_flags(a, p, idx)
    best = {"rule": "thr", "val_f05": -1}
    grid = np.round(np.arange(0.10, 0.96, 0.05), 2)
    for tt in grid:
        for to in grid:
            if to < tt:
                continue
            s = select_pairs(a, b, p, tt, to, idx=idx, top=top)
            f = macro_f05(ev, n_true, a[s], y[s])
            if f > best["val_f05"]:
                best = {"rule": "thr", "t_top": float(tt), "t_other": float(to), "val_f05": f,
                        "lam": None, "pmin": None}
    for pmin in (0.0, 0.2):
        for lam in (0.8, 0.9, 1.0, 1.1, 1.2, 1.4):
            s = select_expected_f(a, b, p, lam=lam, pmin=pmin, idx=idx)
            f = macro_f05(ev, n_true, a[s], y[s])
            if f > best["val_f05"]:
                best.update(rule="ef", lam=lam, pmin=pmin, val_f05=f)
    return best


def train(args):
    names1 = json.load(open(wpath("feature_names.json")))
    a, b, y, X1, p1, R = val_stage1()
    th1 = json.load(open(wpath("thresholds.json")))
    ce = None if args.no_ce else load_ce("ce_val.npy", len(R))
    log(f"cross-encoder feature: {'ON' if ce is not None else 'OFF'}")
    log(f"val pairs {len(a):,} | re-scored (p1>={P_LO}) {len(R):,} | positives kept "
        f"{y[R].sum():,}/{y.sum():,}")
    recs = pd.read_pickle(wpath("train_recs.pkl"))
    X2, names2 = build(recs, a, b, p1, X1[R], R, names1, ce)
    del X1
    ev, n_true, fold_s1 = eval_setup(a)
    p2, iters = oof_stage2(X2, y[R], a[R], names2, ev, fold_s1, args.rounds)
    pf = p1.copy()
    pf[R] = p2
    np.savez(wpath("val_final.npz"), a=a, b=b, y=y, p=pf)
    th2 = tune_rule(a, b, pf, y, ev, n_true)
    s1 = apply_rule(a, b, p1, th1)
    s2 = apply_rule(a, b, pf, th2)
    f1 = macro_f05(ev, n_true, a[s1], y[s1])
    log(f"stage-1 val F0.5 {f1:.5f} | stage-2 (2-fold CV) val F0.5 {th2['val_f05']:.5f} | rule {th2}")
    ctry = recs.country.astype(str).values[ev]
    pos = y == 1
    txt = print_table("VALIDATION RESULTS (held-out train S1 fold, leaderboard formula)", {
        "Stage 1": eval_metrics(ev, n_true, a[s1], y[s1], ctry),
        "Stage 2" + (" + CE" if ce is not None else ""): eval_metrics(ev, n_true, a[s2], y[s2], ctry),
        "Perfect matcher": eval_metrics(ev, n_true, a[pos], y[pos], ctry)})
    open(wpath("results_stage2.txt"), "w").write(txt)
    del recs

    nr = int(np.mean(iters) * 1.1)
    m = lgb.train(PARAMS2, lgb.Dataset(X2, y[R], feature_name=names2), num_boost_round=nr)
    m.save_model(wpath("matcher2.txt"))
    th2.update(stage1_val_f05=f1, rounds=nr, use_ce=ce is not None)
    json.dump(th2, open(wpath("thresholds2.json"), "w"), indent=1)
    imp = sorted(zip(m.feature_importance("gain"), names2), reverse=True)[:15]
    log("stage-2 top features: " + ", ".join(f"{n}:{g_:.0f}" for g_, n in imp))
    return th2


def test_final_probs(ce_override=None, save_name="test_final.npz"):
    """Stage-2 probabilities for every test candidate pair (p1 where not re-scored).
    ce_override: cross-encoder scores aligned with test_s2.npz['r'] to use instead of
    ce_test.npy (stage-2 model unchanged)."""
    th2 = json.load(open(wpath("thresholds2.json")))
    recs = pd.read_pickle(wpath("test_recs.pkl"))
    C = np.load(wpath("test_cands.npz"))
    A, B = C["a"].astype(np.int64), C["b"].astype(np.int64)
    s2 = np.load(wpath("test_s2.npz"))
    R, X1r, p1 = s2["r"], s2["X"], s2["p"].astype(np.float64)
    names1 = json.load(open(wpath("feature_names.json")))
    ce = None
    if th2.get("use_ce"):
        ce = load_ce("ce_test.npy", len(R)) if ce_override is None else np.asarray(ce_override)
        assert ce is not None and len(ce) == len(R), "cross-encoder scores do not match test_s2.npz"
    log(f"test pairs {len(A):,} | re-scored {len(R):,}")
    X2, names2 = build(recs, A, B, p1, X1r, R, names1, ce)
    m = lgb.Booster(model_file=wpath("matcher2.txt"))
    assert m.feature_name() == names2, "feature mismatch between matcher2.txt and test features"
    pf = p1.copy()
    pf[R] = m.predict(X2, num_threads=int(os.environ.get("OMP_NUM_THREADS", "16")))
    np.savez(wpath(save_name), p=pf)
    return recs, A, B, pf, th2


def predict(force):
    from s6_predict import write_lists
    th2 = json.load(open(wpath("thresholds2.json")))
    gain = th2["val_f05"] - th2["stage1_val_f05"]
    if gain <= 0.0002 and not force:
        log(f"stage-2 gain {gain:+.5f} too small; keeping stage-1 outputs")
        return
    recs, A, B, pf, th2 = test_final_probs()
    s = apply_rule(A, B, pf, th2)
    ids = recs.entity_id.values
    s1_order = np.where(recs.src.values == 1)[0]
    write_lists(os.path.join(OUT, "matching_results.tsv"), "matched_entity_ids",
                s1_order, ids, A[s], B[s])
    cnt = np.bincount(A[s], minlength=len(recs))[s1_order]
    ctry = recs.country.astype(str).values[s1_order]
    for c in sorted(set(ctry)):
        mm = ctry == c
        log(f"  [{c}] predicted non-empty {(cnt[mm] > 0).mean():.3f} mean matches {cnt[mm].mean():.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=3000)
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--force", action="store_true", help="write stage-2 outputs even without gain")
    ap.add_argument("--no-ce", action="store_true", help="ignore cross-encoder scores")
    args = ap.parse_args()
    th2 = json.load(open(wpath("thresholds2.json"))) if args.skip_train else train(args)
    predict(args.force)
    if os.path.exists(wpath("results_stage2.txt")):
        print("\n" + open(wpath("results_stage2.txt")).read() + "\n")
    print(f"==== VALIDATION F0.5  stage-1 = {th2['stage1_val_f05']:.5f}  |  "
          f"stage-2 = {th2['val_f05']:.5f}  (rule={th2['rule']}, CE={th2.get('use_ce')}) ====",
          flush=True)
    sys.stdout.flush()


if __name__ == "__main__":
    main()
