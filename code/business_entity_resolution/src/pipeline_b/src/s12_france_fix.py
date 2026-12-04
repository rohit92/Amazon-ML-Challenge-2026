"""Stage 12: France address fix + re-scoring of France test pairs, no retraining.

S1 writes the French region ("Lille, Hauts-de-France") while S2/S3 often write the department
("LILLE, Nord"). Train has no France, so the models never learned that these agree; ~32% of
agreed France matches carry the mismatch. common.norm_addr now maps department segments to
their region (SEGMENT_MAP). This script applies that to the existing test artefacts:
 1. re-normalise the addresses of all France test records (raw TSVs + current norm_addr)
 2. recompute the 62 stage-1 features for France pairs only (TF-IDF fitted on all test records
    exactly like s6) and re-score them with the unchanged stage-1 model (matcher.txt)
 3. France pairs with p1 >= P_LO: cross-encoder on the new texts (default: crossenc_fr from
    s11, or --ce crossenc) and the unchanged stage-2 model (matcher2.txt)
 4. US/India probabilities are copied from v4 (test_final.npz): unchanged
 5. decision rule: v4 rule, optionally France-specific thresholds (--fr-t-top / --fr-t-other)
Also prints a label-free uncertainty per S1 (sum over candidates of p(1-p)) by country.
Outputs: output_v4<tag>/ (both TSVs), ensemble_v4/v4<tag>_test_final.tsv.gz,
BER_WORK/test_final_<tag>.npz. With --only-threshold it re-applies thresholds to the saved
probabilities in ~3 min (for France threshold variants).
"""
import argparse
import json
import os
import shutil

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402

import s4_features as s4  # noqa: E402
import s8_stage2 as s8  # noqa: E402
from common import P_LO, apply_rule, load_split_raw, log, norm_addr, wpath  # noqa: E402


def renormalize_country(recs, country):
    """Re-normalise addresses of one country's test records with the current norm_addr
    (department -> region mapping). Modifies recs in place; returns (indices, changed share)."""
    raw = load_split_raw("test")
    assert (raw.entity_id.values == recs.entity_id.values).all(), "record order mismatch"
    adict = json.load(open(wpath("translit.json"), encoding="utf-8"))["addr"]
    fi = np.where(recs.country.astype(str).values == country)[0]
    new = [norm_addr(x, adict)[0] for x in raw.business_address.values[fi]]
    del raw
    changed = float(np.mean([x != y for x, y in zip(new, recs.addr_n.values[fi])]))
    recs.loc[fi, "addr_n"] = new
    recs["addr_len"] = recs.addr_n.str.len().astype(np.int16)
    log(f"{country} records re-normalised: {len(fi):,} | address changed {changed:.3f}")
    return fi, changed


def france_stage1(recs, C, A, B, country):
    """Stage-1 features and probabilities for one country's test pairs, recomputed on the
    current (re-normalised) records. TF-IDF is fitted on all test records in pairs, as in s6.
    Returns (pair indices, feature DataFrame in feature_names order, p1)."""
    fit = np.unique(np.concatenate([A, B]))

    def tfidf_fullfit(recs_, col, a_, b_, kw):
        vec = TfidfVectorizer(sublinear_tf=True, dtype=np.float32, lowercase=False, **kw)
        X = vec.fit_transform(recs_[col].values[fit]).tocsr()
        ia, ib = np.searchsorted(fit, a_), np.searchsorted(fit, b_)
        out = np.empty(len(a_), np.float32)
        for s_ in range(0, len(a_), s4.CHUNK):
            e_ = s_ + s4.CHUNK
            out[s_:e_] = np.asarray(X[ia[s_:e_]].multiply(X[ib[s_:e_]]).sum(1)).ravel()
        return out
    orig = s4._pair_tfidf
    s4._pair_tfidf = tfidf_fullfit
    try:
        fp = np.where(recs.country.astype(str).values[A] == country)[0]
        log(f"{country} pairs: {len(fp):,} of {len(A):,}")
        names1 = json.load(open(wpath("feature_names.json")))
        X1 = s4.compute_features(recs, C, A[fp], B[fp], C["cos"][fp], C["rank_f"][fp],
                                 C["rank_r"][fp])[names1]
    finally:
        s4._pair_tfidf = orig
    p1 = lgb.Booster(model_file=wpath("matcher.txt")).predict(
        X1.values, num_threads=int(os.environ.get("OMP_NUM_THREADS", "16")))
    return fp, X1, p1


def uncertainty(A, pf, mask, n):
    """Mean over S1 (with candidates in mask) of sum_c p(1-p)."""
    u = np.bincount(A[mask], weights=pf[mask] * (1 - pf[mask]), minlength=n)
    has = np.bincount(A[mask], minlength=n) > 0
    return float(u[has].mean())


def apply_country_rule(A, B, pf, th2, fr_pair, fr_tt, fr_to):
    if fr_tt is None and fr_to is None:
        return apply_rule(A, B, pf, th2)
    th_fr = dict(th2, rule="thr",
                 t_top=th2["t_top"] if fr_tt is None else fr_tt,
                 t_other=th2["t_other"] if fr_to is None else fr_to)
    out = []
    for m, th in ((~fr_pair, th2), (fr_pair, th_fr)):
        ix = np.where(m)[0]
        out.append(ix[apply_rule(A[ix], B[ix], pf[ix], th)])
    return np.concatenate(out)


def write_outputs(args, recs, A, B, pf, th2, fr_pair):
    from s6_predict import write_lists
    s = apply_country_rule(A, B, pf, th2, fr_pair, args.fr_t_top, args.fr_t_other)
    ids = recs.entity_id.values
    odir = f"output_v4{args.tag}"
    os.makedirs(odir, exist_ok=True)
    s1_order = np.where(recs.src.values == 1)[0]
    write_lists(os.path.join(odir, "matching_results.tsv"), "matched_entity_ids",
                s1_order, ids, A[s], B[s])
    if os.path.exists("output_v4/candidate_pairs.tsv"):
        shutil.copy("output_v4/candidate_pairs.tsv", os.path.join(odir, "candidate_pairs.tsv"))
    n = len(recs)
    cnt = np.bincount(A[s], minlength=n)[s1_order]
    ctry = recs.country.astype(str).values[s1_order]
    for c in sorted(set(ctry)):
        mm = ctry == c
        log(f"  [{c}] predicted non-empty {(cnt[mm] > 0).mean():.3f} mean matches {cnt[mm].mean():.2f}")
    for name, fn in (("v4", "test_final.npz"), ("v4fr", "test_final_fr.npz")):
        if os.path.exists(wpath(fn)):
            po = np.load(wpath(fn))["p"]
            so = apply_rule(A, B, po, th2)
            ko, kn = np.unique(A[so] * n + B[so]), np.unique(A[s] * n + B[s])
            log(f"selected pairs {name} {len(ko):,} -> v4{args.tag} {len(kn):,} | added "
                f"{len(np.setdiff1d(kn, ko)):,} | removed {len(np.setdiff1d(ko, kn)):,}")
    rule = dict(th2)
    if args.fr_t_top is not None or args.fr_t_other is not None:
        rule["france_t_top"] = args.fr_t_top if args.fr_t_top is not None else th2["t_top"]
        rule["france_t_other"] = args.fr_t_other if args.fr_t_other is not None else th2["t_other"]
    json.dump({k: v for k, v in rule.items() if k != "names"},
              open(os.path.join(odir, "decision.json"), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ce", default="crossenc_fr", help="cross-encoder dir in BER_WORK for France")
    ap.add_argument("--tag", default="fx")
    ap.add_argument("--country", default="France")
    ap.add_argument("--fr-t-top", type=float, default=None, help="France-only t_top")
    ap.add_argument("--fr-t-other", type=float, default=None, help="France-only t_other")
    ap.add_argument("--only-threshold", action="store_true",
                    help="reuse test_final_<tag>.npz and only re-apply thresholds")
    ap.add_argument("--out-dir", default="ensemble_v4")
    ap.add_argument("--no-export", action="store_true")
    ap.add_argument("--infer-batch", type=int, default=2048)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    th2 = json.load(open(wpath("thresholds2.json")))
    recs = pd.read_pickle(wpath("test_recs.pkl"))
    C = dict(np.load(wpath("test_cands.npz")))
    C["a"], C["b"] = C["a"].astype(np.int64), C["b"].astype(np.int64)
    A, B = C["a"], C["b"]
    n = len(recs)
    fr_rec = recs.country.astype(str).values == args.country
    fr_pair = fr_rec[A]
    save = wpath(f"test_final_{args.tag}.npz")

    if not args.only_threshold:
        # 1. re-normalise France addresses from the raw TSVs (row order == test_recs order)
        renormalize_country(recs, args.country)

        # 2. stage-1 features + probabilities for France pairs
        fp, X1, p1 = france_stage1(recs, C, A, B, args.country)
        Af, Bf = A[fp], B[fp]
        names1 = list(X1.columns)
        base1 = np.load(wpath("test_s2.npz"))["p"][fp]
        log(f"stage-1 France: mean p old {base1.mean():.4f} -> new {p1.mean():.4f} | "
            f"share in (0.1, 0.9) old {((base1 > .1) & (base1 < .9)).mean():.4f} -> "
            f"new {((p1 > .1) & (p1 < .9)).mean():.4f}")

        # 3. stage 2 on France re-score set with the cross-encoder on the new texts
        R = np.where(p1 >= P_LO)[0]
        ce = None
        if th2.get("use_ce"):
            import torch
            from s11_france_ce import load_scorer
            from s9_cross_encoder import score, texts
            m, tok = load_scorer(wpath(args.ce), torch)
            log(f"cross-encoder {args.ce} on {len(R):,} {args.country} pairs")
            ce = score(m, tok, texts(recs, Af[R]), texts(recs, Bf[R]), args, torch)
            del m
            torch.cuda.empty_cache()
        X2, names2 = s8.build(recs, Af, Bf, p1, X1.values[R], R, names1, ce)
        m2 = lgb.Booster(model_file=wpath("matcher2.txt"))
        assert m2.feature_name() == names2, "feature mismatch with matcher2.txt"
        pfr = p1.copy()
        pfr[R] = m2.predict(X2, num_threads=int(os.environ.get("OMP_NUM_THREADS", "16")))

        # 4. combine with v4 (US/India unchanged)
        pf = np.load(wpath("test_final.npz"))["p"].astype(np.float64)
        old_fr = pf[fp].copy()
        pf[fp] = pfr
        np.savez(save, p=pf)
        log(f"final France: share in (0.1, 0.9) old {((old_fr > .1) & (old_fr < .9)).mean():.4f} -> "
            f"new {((pfr > .1) & (pfr < .9)).mean():.4f}")
        for c in sorted(set(recs.country.astype(str).values[A])):
            mc = recs.country.astype(str).values[A] == c
            po = np.load(wpath("test_final.npz"))["p"]
            log(f"  uncertainty per S1 [{c}]: v4 {uncertainty(A, po, mc, n):.4f} -> "
                f"v4{args.tag} {uncertainty(A, pf, mc, n):.4f}")
    else:
        pf = np.load(save)["p"]
        log(f"re-applying thresholds to {save}")

    write_outputs(args, recs, A, B, pf, th2, fr_pair)
    if not args.no_export and not args.only_threshold:
        from s10_export import write_gz
        os.makedirs(args.out_dir, exist_ok=True)
        ids = recs.entity_id.values
        write_gz(os.path.join(args.out_dir, f"v4{args.tag}_test_final.tsv.gz"),
                 pd.DataFrame({"source1_entity_id": ids[A], "candidate_entity_id": ids[B], "p_final": pf}))
    log("done")


if __name__ == "__main__":
    main()
