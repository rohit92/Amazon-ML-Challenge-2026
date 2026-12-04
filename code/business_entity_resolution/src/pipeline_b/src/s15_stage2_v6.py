"""Stage 15: stage 2 "v6" = v4 stage 2 + a second multilingual cross-encoder (CE2, s14)
+ the France department -> region address fix, retrained on the held-out 'mva' fold.

Validation (US/India, 150k mva S1): the v4 re-score set R (stage-1 p >= 0.01) gets the v4
features (62 stage-1 + cluster + CE1 = v4 MiniLM cross-encoder) plus CE2 features. LightGBM,
2-fold CV by S1 (out-of-fold), then the decision rule is tuned twice:
  train-like  (plain leaderboard formula)
  TEST-LIKE   (ghost false positives count ghost_w ~1.89 times, as test has ~1.9x more ghosts)
A results table compares Stage 1, v4 stage 2 (if val_final.npz exists) and v6.

Test: France records are re-normalised, France stage-1 features/probabilities recomputed
(s12), the re-score set rebuilt; CE1 for US/India comes from ce_test.npy (v4), for France from
--ce1-fr (default crossenc_fr_r2 if present, else crossenc) on the fixed text; CE2 scores every
re-scored pair. Writes output_v6/ (TEST-LIKE rule), output_v6_tl/ (train-like rule), and
ensemble_v6/ (v6_val_final.tsv.gz OOF, v6_test_final.tsv.gz all pairs, decision.json).
"""
import argparse
import json
import os
import shutil

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import s12_france_fix as s12  # noqa: E402
import s8_stage2 as s8  # noqa: E402
from common import (P_LO, apply_rule, assign_best, eval_metrics, ghost_weight, log,  # noqa: E402
                    macro_f05, print_table, select_expected_f, select_pairs, top_flags, wpath)
from s10_export import write_gz  # noqa: E402


def ce2_features(a, R, ce2):
    F = s8.ce_features(a, R, ce2)
    F.columns = ["ce2_" + c[3:] if c.startswith("ce_") else "ce2" for c in F.columns]
    return F


def build6(recs, a, b, p1, X1r, R, names1, ce1, ce2):
    X2, names2 = s8.build(recs, a, b, p1, X1r, R, names1, ce1)
    F2 = ce2_features(a, R, ce2)
    F2["ce_mean12"] = (np.asarray(ce1, np.float32) + np.asarray(ce2, np.float32)) / 2
    F2["ce_diff12"] = np.abs(np.asarray(ce1, np.float32) - np.asarray(ce2, np.float32))
    return np.hstack([X2, F2.values.astype(np.float32)]), names2 + list(F2.columns)


def tune(a, b, p, y, ev, n_true, w=None):
    idx = assign_best(a, b, p)
    top = top_flags(a, p, idx)
    best = {"rule": "thr", "val_f05": -1.0}
    grid = np.round(np.arange(0.10, 0.96, 0.05), 2)
    for tt in grid:
        for to in grid:
            if to < tt:
                continue
            s = select_pairs(a, b, p, tt, to, idx=idx, top=top)
            f = macro_f05(ev, n_true, a[s], y[s], None if w is None else w[s])
            if f > best["val_f05"]:
                best = {"rule": "thr", "t_top": float(tt), "t_other": float(to), "val_f05": f,
                        "lam": None, "pmin": None}
    for pmin in (0.0, 0.2):
        for lam in (0.8, 0.9, 1.0, 1.1, 1.2, 1.4):
            s = select_expected_f(a, b, p, lam=lam, pmin=pmin, idx=idx)
            f = macro_f05(ev, n_true, a[s], y[s], None if w is None else w[s])
            if f > best["val_f05"]:
                best.update(rule="ef", lam=lam, pmin=pmin, val_f05=f)
    return best


def load_ce2_model(torch):
    from s11_france_ce import load_scorer
    return load_scorer(wpath("crossenc2"), torch)


def val_part(args, torch):
    names1 = json.load(open(wpath("feature_names.json")))
    a, b, y, X1, p1, R = s8.val_stage1()
    ce1 = s8.load_ce("ce_val.npy", len(R))
    assert ce1 is not None, "ce_val.npy (v4) missing"
    recs = pd.read_pickle(wpath("train_recs.pkl"))
    c2p = wpath("ce2_val.npy")
    if os.path.exists(c2p) and len(np.load(c2p)) == len(R):
        ce2 = np.load(c2p)
        log("CE2 validation scores: cached")
    else:
        from s9_cross_encoder import score, texts
        m, tok = load_ce2_model(torch)
        log(f"CE2 scoring {len(R):,} validation pairs")
        ce2 = score(m, tok, texts(recs, a[R]), texts(recs, b[R]), args, torch)
        np.save(c2p, ce2)
        del m
        torch.cuda.empty_cache()
    yr = y[R]
    log(f"val re-score set acc: CE1 {((ce1 >= .5) == yr).mean():.4f} | CE2 {((ce2 >= .5) == yr).mean():.4f} "
        f"| mean {(((ce1 + ce2) / 2 >= .5) == yr).mean():.4f}")

    X2, names2 = build6(recs, a, b, p1, X1[R], R, names1, ce1, ce2)
    del X1
    ev, n_true, fold_s1 = s8.eval_setup(a)
    p2, iters = s8.oof_stage2(X2, yr, a[R], names2, ev, fold_s1, args.rounds)
    pf = p1.copy()
    pf[R] = p2

    gt = np.load(wpath("train_gt.npz"))
    owner = np.full(len(recs), -1, np.int64)
    owner[gt["b"]] = gt["a"]
    gw = ghost_weight()
    wpair = np.where((y == 0) & (owner[b] < 0), gw, 1.0)
    th_tl = tune(a, b, pf, y, ev, n_true)
    th_te = tune(a, b, pf, y, ev, n_true, wpair)
    log(f"v6 rule train-like {th_tl}")
    log(f"v6 rule TEST-LIKE  {th_te}")

    ctry = recs.country.astype(str).values[ev]
    del recs

    def em(sel):
        return eval_metrics(ev, n_true, a[sel], y[sel], ctry, wpair[sel], gw)
    th1 = json.load(open(wpath("thresholds.json")))
    cols = {"Stage 1": em(apply_rule(a, b, p1, th1))}
    if os.path.exists(wpath("val_final.npz")):
        v4 = np.load(wpath("val_final.npz"))
        if len(v4["p"]) == len(pf) and (v4["a"] == a).all():
            th4 = json.load(open(wpath("thresholds2.json")))
            cols["Stage 2 v4"] = em(apply_rule(a, b, v4["p"], th4))
    cols["v6 train-like rule"] = em(apply_rule(a, b, pf, th_tl))
    cols["v6 TEST-LIKE rule"] = em(apply_rule(a, b, pf, th_te))
    cols["Perfect matcher"] = em(np.where(y == 1)[0])
    txt = print_table("VALIDATION v6 (CE1 + CE2) | TEST-LIKE row = best leaderboard estimate", cols)
    open(wpath("results_v6.txt"), "w").write(txt)

    nr = int(np.mean(iters) * 1.1) + 1
    m = lgb.train(s8.PARAMS2, lgb.Dataset(X2, yr, feature_name=names2), num_boost_round=nr)
    m.save_model(wpath("matcher6.txt"))
    json.dump({"train_like": th_tl, "test_like": th_te, "ghost_w": gw, "rounds": nr, "names": names2},
              open(wpath("thresholds6.json"), "w"), indent=1)
    imp = sorted(zip(m.feature_importance("gain"), names2), reverse=True)[:15]
    log("v6 top features: " + ", ".join(f"{n}:{g_:.0f}" for g_, n in imp))

    os.makedirs(args.out_dir, exist_ok=True)
    ids = pd.read_pickle(wpath("train_recs.pkl"))["entity_id"].values
    write_gz(os.path.join(args.out_dir, "v6_val_final.tsv.gz"),
             pd.DataFrame({"s1_id": ids[a], "t_id": ids[b], "p_final": pf, "label": y.astype(np.int8)}))


def test_part(args, torch):
    from s9_cross_encoder import score, texts
    from s11_france_ce import load_scorer
    cfg = json.load(open(wpath("thresholds6.json")))
    names1 = json.load(open(wpath("feature_names.json")))
    recs = pd.read_pickle(wpath("test_recs.pkl"))
    s12.renormalize_country(recs, args.country)
    C = dict(np.load(wpath("test_cands.npz")))
    C["a"], C["b"] = C["a"].astype(np.int64), C["b"].astype(np.int64)
    A, B = C["a"], C["b"]
    s2 = np.load(wpath("test_s2.npz"))
    r_old, X_old, p_old = s2["r"], s2["X"], s2["p"].astype(np.float64)

    fp, X1f, p1f = s12.france_stage1(recs, C, A, B, args.country)
    p1 = p_old.copy()
    p1[fp] = p1f
    fr_pair = np.zeros(len(A), bool)
    fr_pair[fp] = True
    R = np.where(p1 >= P_LO)[0]
    us = ~fr_pair[R]
    pos_old = np.searchsorted(r_old, R[us])
    assert (r_old[pos_old] == R[us]).all(), "US/India re-score set differs from test_s2.npz"
    X1r = np.empty((len(R), len(names1)), np.float32)
    X1r[us] = X_old[pos_old]
    X1r[~us] = X1f.values[np.searchsorted(fp, R[~us])]
    log(f"test re-score set {len(R):,} (US/India {us.sum():,}, {args.country} {(~us).sum():,})")

    ce_old = np.load(wpath("ce_test.npy"))
    ce_old = ce_old[:, 0] if ce_old.ndim == 2 else ce_old
    assert len(ce_old) == len(r_old), "ce_test.npy does not match test_s2.npz"
    ce1 = np.empty(len(R), np.float32)
    ce1[us] = ce_old[pos_old]
    fr_model = args.ce1_fr or ("crossenc_fr_r2" if os.path.isdir(wpath("crossenc_fr_r2")) else "crossenc")
    m, tok = load_scorer(wpath(fr_model), torch)
    log(f"CE1 for {args.country}: {fr_model} on {(~us).sum():,} pairs")
    ce1[~us] = score(m, tok, texts(recs, A[R[~us]]), texts(recs, B[R[~us]]), args, torch)
    del m
    torch.cuda.empty_cache()

    c2p = wpath("ce2_test.npz")
    if os.path.exists(c2p) and np.array_equal(np.load(c2p)["r"], R):
        ce2 = np.load(c2p)["s"]
        log("CE2 test scores: cached")
    else:
        m, tok = load_ce2_model(torch)
        log(f"CE2 scoring {len(R):,} test pairs")
        ce2 = score(m, tok, texts(recs, A[R]), texts(recs, B[R]), args, torch)
        np.savez(c2p, r=R, s=ce2)
        del m
        torch.cuda.empty_cache()

    X2, names2 = build6(recs, A, B, p1, X1r, R, names1, ce1, ce2)
    assert names2 == cfg["names"], "feature mismatch with matcher6.txt"
    pf = p1.copy()
    pf[R] = lgb.Booster(model_file=wpath("matcher6.txt")).predict(
        X2, num_threads=int(os.environ.get("OMP_NUM_THREADS", "16")))
    np.savez(wpath("test_final_v6.npz"), p=pf)

    from s6_predict import write_lists
    ids = recs.entity_id.values
    s1_order = np.where(recs.src.values == 1)[0]
    n = len(recs)
    ctry_pair = recs.country.astype(str).values[A]
    base = np.load(wpath("test_final.npz"))["p"] if os.path.exists(wpath("test_final.npz")) else None
    for c in sorted(set(ctry_pair)):
        mc = ctry_pair == c
        msg = f"  uncertainty per S1 [{c}]: v6 {s12.uncertainty(A, pf, mc, n):.4f}"
        if base is not None:
            msg += f" (v4 {s12.uncertainty(A, base, mc, n):.4f})"
        log(msg)
    for mode, odir in (("test_like", "output_v6"), ("train_like", "output_v6_tl")):
        th = cfg[mode]
        s = s12.apply_country_rule(A, B, pf, th, fr_pair, args.fr_t_top, args.fr_t_other) \
            if th["rule"] == "thr" else apply_rule(A, B, pf, th)
        os.makedirs(odir, exist_ok=True)
        write_lists(os.path.join(odir, "matching_results.tsv"), "matched_entity_ids",
                    s1_order, ids, A[s], B[s])
        if os.path.exists("output_v4/candidate_pairs.tsv"):
            shutil.copy("output_v4/candidate_pairs.tsv", os.path.join(odir, "candidate_pairs.tsv"))
        cnt = np.bincount(A[s], minlength=n)[s1_order]
        ctry = recs.country.astype(str).values[s1_order]
        log(f"{odir} ({mode}: {th['rule']}): " + " | ".join(
            f"{c} non-empty {(cnt[ctry == c] > 0).mean():.3f} mean {cnt[ctry == c].mean():.2f}"
            for c in sorted(set(ctry))))
    os.makedirs(args.out_dir, exist_ok=True)
    json.dump({"pipeline": "v6: v4 stage 2 + CE2 (bge-reranker-base) + France address fix",
               "probability_column": "p_final", "exclusive_assignment": True,
               "rule_test_like": cfg["test_like"], "rule_train_like": cfg["train_like"],
               "ghost_w": cfg["ghost_w"]},
              open(os.path.join(args.out_dir, "decision.json"), "w"), indent=1)
    write_gz(os.path.join(args.out_dir, "v6_test_final.tsv.gz"),
             pd.DataFrame({"source1_entity_id": ids[A], "candidate_entity_id": ids[B], "p_final": pf}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["all", "val", "test"], default="all")
    ap.add_argument("--rounds", type=int, default=3000)
    ap.add_argument("--ce1-fr", default=None, help="CE1 model dir for France (default crossenc_fr_r2)")
    ap.add_argument("--country", default="France")
    ap.add_argument("--fr-t-top", type=float, default=None)
    ap.add_argument("--fr-t-other", type=float, default=None)
    ap.add_argument("--out-dir", default="ensemble_v6")
    ap.add_argument("--infer-batch", type=int, default=1024)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    import torch
    if args.stage in ("all", "val"):
        val_part(args, torch)
    if args.stage in ("all", "test"):
        test_part(args, torch)
    if os.path.exists(wpath("results_v6.txt")):
        print("\n" + open(wpath("results_v6.txt")).read())
    log("done")


if __name__ == "__main__":
    main()
