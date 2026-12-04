"""Stage 10: export final (stage-2) probabilities and the decision rule for ensembling.

Writes to --out-dir (default ./ensemble_v4):
  v4_val_final.tsv.gz   s1_id, t_id, p_final, label
                        every candidate pair of the 150k held-out 'mva' S1; p_final is the
                        out-of-fold stage-2 probability (p1 for pairs not re-scored)
  v4_test_final.tsv.gz  source1_entity_id, candidate_entity_id, p_final
                        ALL test candidate pairs; stage-2 probability for re-scored pairs
                        (stage-1 p >= 0.01), stage-1 probability for the rest
  decision.json         the exact decision rule applied to p_final
  requirements_frozen.txt
Reuses val_final.npz / test_final.npz written by s8 when present, otherwise recomputes them
exactly (same folds, seed and parameters as s8 for validation; saved matcher2.txt for test).
Self-checks: validation F0.5 reproduces thresholds2.json, and the test selection reproduces
an existing matching_results.tsv (--compare).
"""
import argparse
import gzip
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd

import s8_stage2 as s8
from common import apply_rule, log, macro_f05, read_tsv, wpath


def write_gz(path, df, chunk=2_000_000):
    with gzip.open(path, "wt", compresslevel=1, encoding="utf-8") as f:
        df.iloc[:0].to_csv(f, sep="\t", index=False)
        for s in range(0, len(df), chunk):
            df.iloc[s:s + chunk].to_csv(f, sep="\t", index=False, header=False, float_format="%.6g")
            log(f"    {path}: {min(len(df), s + chunk):,}/{len(df):,} rows")


def val_part(out, th2):
    recs = pd.read_pickle(wpath("train_recs.pkl"))
    if os.path.exists(wpath("val_final.npz")):
        d = np.load(wpath("val_final.npz"))
        a, b, y, pf = d["a"], d["b"], d["y"], d["p"]
        log("validation: using val_final.npz written by s8")
    else:
        log("validation: recomputing out-of-fold stage-2 probabilities (same folds/seed as s8)")
        names1 = json.load(open(wpath("feature_names.json")))
        a, b, y, X1, p1, R = s8.val_stage1()
        ce = s8.load_ce("ce_val.npy", len(R)) if th2.get("use_ce") else None
        if th2.get("use_ce") and ce is None:
            raise SystemExit("ce_val.npy missing/mismatched but stage 2 used the cross-encoder")
        X2, names2 = s8.build(recs, a, b, p1, X1[R], R, names1, ce)
        del X1
        ev, _, fold_s1 = s8.eval_setup(a)
        p2, _ = s8.oof_stage2(X2, y[R], a[R], names2, ev, fold_s1)
        pf = p1.copy()
        pf[R] = p2
        np.savez(wpath("val_final.npz"), a=a, b=b, y=y, p=pf)
    ev, n_true, _ = s8.eval_setup(a)
    s = apply_rule(a, b, pf, th2)
    f = macro_f05(ev, n_true, a[s], y[s])
    log(f"CHECK validation F0.5 from exported p_final: {f:.5f} (stage 2 reported {th2['val_f05']:.5f})")
    ids = recs.entity_id.values
    write_gz(os.path.join(out, "v4_val_final.tsv.gz"),
             pd.DataFrame({"s1_id": ids[a], "t_id": ids[b], "p_final": pf, "label": y.astype(np.int8)}))
    return f


def test_part(out, th2, compare):
    if os.path.exists(wpath("test_final.npz")):
        log("test: using test_final.npz written by s8")
        recs = pd.read_pickle(wpath("test_recs.pkl"))
        C = np.load(wpath("test_cands.npz"))
        A, B = C["a"].astype(np.int64), C["b"].astype(np.int64)
        pf = np.load(wpath("test_final.npz"))["p"]
    else:
        log("test: scoring with the saved stage-2 model matcher2.txt")
        recs, A, B, pf, _ = s8.test_final_probs()
    ids = recs.entity_id.values
    s = apply_rule(A, B, pf, th2)
    if compare and os.path.exists(compare):
        mr = read_tsv(compare)
        m = mr.matched_entity_ids.str.strip()
        ex = pd.DataFrame({"a": mr.source1_entity_id.values[m != ""], "b": m.values[m != ""]})
        ex["b"] = ex.b.str.split(",")
        ex = ex.explode("b")
        theirs = pd.Index(ex.a + "|" + ex.b)
        ours = pd.Index(pd.Series(ids[A[s]]) + "|" + pd.Series(ids[B[s]]))
        both = int(ours.isin(theirs).sum())
        log(f"CHECK vs {compare}: pairs ours {len(ours):,} | file {len(theirs):,} | identical {both:,}")
    write_gz(os.path.join(out, "v4_test_final.tsv.gz"),
             pd.DataFrame({"source1_entity_id": ids[A], "candidate_entity_id": ids[B], "p_final": pf}))
    return len(A)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="ensemble_v4")
    ap.add_argument("--compare", default="output_v4/matching_results.tsv",
                    help="existing matching_results.tsv to reproduce")
    ap.add_argument("--skip-val", action="store_true")
    ap.add_argument("--skip-test", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    th2 = json.load(open(wpath("thresholds2.json")))

    f = None if args.skip_val else val_part(args.out_dir, th2)
    n = None if args.skip_test else test_part(args.out_dir, th2, args.compare)

    dec = {
        "pipeline": "v4: stage-1 LightGBM -> stage-2 LightGBM with cross-encoder + cluster features",
        "probability_column": "p_final",
        "exclusive_assignment": True,
        "assignment": "applied first: each S2/S3 record is kept only for the S1 where its p_final "
                      "is highest among all S1 candidates listing it (ties: first pair in file order)",
        "rule": th2["rule"],
        "validation_f05_train_like": round(th2["val_f05"], 5),
        "validation_f05_stage1": round(th2.get("stage1_val_f05", float("nan")), 5),
        "validation_note": "random 150k-S1 held-out fold, NOT ghost-weighted; test has ~1.9x more "
                           "ownerless look-alikes, so expect the leaderboard to be lower",
    }
    if th2["rule"] == "thr":
        dec.update(t_top=th2["t_top"], t_other=th2["t_other"],
                   accept="per S1, over its assigned candidates: the highest-p one is accepted if "
                          "p_final >= t_top, every other one if p_final >= t_other")
    else:
        dec.update(lam=th2["lam"], pmin=th2["pmin"],
                   accept="per S1, keep the top-k candidates (k >= 0) maximising plug-in expected F0.5")
    if f is not None:
        dec["check_val_f05_from_export"] = round(f, 5)
    if n is not None:
        dec["test_pairs_exported"] = n
    json.dump(dec, open(os.path.join(args.out_dir, "decision.json"), "w"), indent=1)
    fr = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
    open(os.path.join(args.out_dir, "requirements_frozen.txt"), "w").write(fr)
    log(f"done -> {args.out_dir}/")
    print(json.dumps(dec, indent=1))


if __name__ == "__main__":
    main()
