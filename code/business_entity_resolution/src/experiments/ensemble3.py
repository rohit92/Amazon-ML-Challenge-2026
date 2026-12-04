"""Three-pipeline ensemble: pipeline A (ours), B and C (two other team pipelines).

On the union of the three candidate sets, p = sum_i w_i p_i / sum_i w_i over the pipelines that have
the pair (a pair missing from a pipeline does not count as 0). The weights (a grid on the simplex, then
a finer grid around the best) and the decision rule are tuned on the S1 entities held out in ALL
three pipelines: our part 3 ∩ B's validation fold ∩ C's out-of-fold (Q) set. Same distractor-weighted
macro F0.5 as compare_ensemble.py, so the result is directly comparable with the two-pipeline 0.98968.

Usage:
  python ensemble3.py val  --a part3_stage2_ts.parquet --b B_VAL.tsv.gz --c C_VAL.tsv.gz [--c-col p_raw] \
                           [--out ensemble3_decision.json]
  python ensemble3.py test --a-probs test_probs_stage2_ts_r2.npy --b B_TEST.tsv.gz --c C_TEST.tsv.gz \
                           [--decision ensemble3_decision.json] --out-dir output_ens3
  A validation file for B / C: columns s1_id, t_id, <prob> (+ optional label); for the test: first three
  columns source1_entity_id, candidate_entity_id, prob.
"""
import argparse
import itertools
import json
import time

import numpy as np
import pandas as pd

import config
from blocking import load_split
from decide import apply_rule, tune, write_id_lists
from evaluate import load_ground_truth_pairs
from train import PARAMS_PATH, distractor_mask

W_DISTRACTOR = 1.9


def keyed(s1_ix, t_ix, nt, s1_ids, t_ids, p):
    a = s1_ix.get_indexer(s1_ids).astype(np.int64)
    b = t_ix.get_indexer(t_ids).astype(np.int64)
    ok = (a >= 0) & (b >= 0)
    return pd.Series(np.asarray(p, dtype=np.float32)[ok], index=a[ok] * nt + b[ok]).groupby(level=0).max()


def combine(m: pd.DataFrame, w):
    """Weighted mean over the pipelines that have the pair."""
    v = m.to_numpy(np.float32)
    has = ~np.isnan(v)
    wv = np.asarray(w, dtype=np.float32)[None, :] * has
    return (np.nansum(v * wv, axis=1) / np.maximum(wv.sum(axis=1), 1e-9)).astype(np.float32)


def simplex(step):
    k = int(round(1 / step))
    return [(i * step, j * step, round(1 - (i + j) * step, 6)) for i in range(k + 1) for j in range(k + 1 - i)]


def run_val(a_file, b_file, c_file, c_col, out_name):
    t0 = time.time()
    dec = json.loads(PARAMS_PATH.read_text())
    s1, t = load_split("train", ["id"])
    gt = load_ground_truth_pairs()
    nt = np.int64(len(t))
    s1_ix, t_ix = pd.Index(s1["id"]), pd.Index(t["id"])
    lo = dec["train_frac"] + dec["valid_frac"]
    u = np.random.default_rng(config.SEED).random(len(s1))
    ours_eval = pd.Index(s1["id"][(u >= lo) & (u < lo + 0.1)])
    bv = pd.read_csv(b_file, sep="\t")
    cv = pd.read_csv(c_file, sep="\t")
    b_col = [c for c in bv.columns if c not in ("s1_id", "t_id", "label")][0]
    c_col = c_col or [c for c in cv.columns if c not in ("s1_id", "t_id", "label")][0]
    common = ours_eval.intersection(pd.Index(bv["s1_id"].unique())).intersection(pd.Index(cv["s1_id"].unique()))
    print(f"S1 held out in all three pipelines: {len(common):,} (B col {b_col}, C col {c_col})", flush=True)
    p3 = pd.read_parquet(config.WORK_DIR / a_file)
    p3 = p3[s1_ix.take(p3["s1"].to_numpy()).isin(common)]
    A = pd.Series(p3["q"].to_numpy(np.float32), index=p3["s1"].to_numpy(np.int64) * nt + p3["t"].to_numpy(np.int64))
    A = A.groupby(level=0).max()
    bv, cv = bv[bv["s1_id"].isin(common)], cv[cv["s1_id"].isin(common)]
    B = keyed(s1_ix, t_ix, nt, bv["s1_id"], bv["t_id"], bv[b_col])
    C = keyed(s1_ix, t_ix, nt, cv["s1_id"], cv["t_id"], cv[c_col])
    m = pd.concat({"A": A, "B": B, "C": C}, axis=1)
    keys = m.index.to_numpy(np.int64)
    si, ti = keys // nt, keys % nt
    gtc = gt[gt["s1_id"].isin(common)]
    gk = s1_ix.get_indexer(gtc["s1_id"]).astype(np.int64) * nt + t_ix.get_indexer(gtc["t_id"]).astype(np.int64)
    y = np.isin(keys, gk).astype(np.int8)
    w_d = np.where((y == 0) & distractor_mask(t, gt)[ti], W_DISTRACTOR, 1.0)
    ids = pd.Index(common)
    s1_idx = ids.get_indexer(s1["id"].to_numpy()[si])
    n_true = gtc.groupby("s1_id").size().reindex(ids, fill_value=0).to_numpy()
    ev = np.ones(len(ids), dtype=bool)
    rec = {k: np.isin(gk, m.index[m[k].notna()].to_numpy()).mean() for k in "ABC"}
    print(f"union pairs {len(m):,}; candidate recall A {rec['A']:.4f} B {rec['B']:.4f} C {rec['C']:.4f} "
          f"union {np.isin(gk, keys).mean():.4f} ({time.time() - t0:.0f}s)", flush=True)

    def score(w):
        d = tune(s1_idx, ti, y, combine(m, w), n_true, ev, log=lambda *_: None, w=w_d)
        return d["valid_f05"], d

    res = {}
    for w in [(1, 0, 0), (0, 1, 0), (0, 0, 1), (0.75, 0.25, 0.0)] + simplex(0.2):
        w = tuple(float(x) for x in w)
        if w in res or sum(w) == 0:
            continue
        res[w] = score(w)
        print(f"  w(A,B,C)={w}: F0.5 {res[w][0]:.5f} ({time.time() - t0:.0f}s)", flush=True)
    best = max(res, key=lambda k: res[k][0])
    for dw in itertools.product((-0.1, 0.0, 0.1), repeat=2):          # finer grid around the best
        wa, wb = best[0] + dw[0], best[1] + dw[1]
        wc = 1 - wa - wb
        w = tuple(round(x, 3) for x in (wa, wb, wc))
        if min(w) < -1e-9 or w in res:
            continue
        res[w] = score(w)
        print(f"  w(A,B,C)={w}: F0.5 {res[w][0]:.5f}", flush=True)
    best = max(res, key=lambda k: res[k][0])
    two = res[(0.75, 0.25, 0.0)][0]
    out = dict(res[best][1], w=list(best), c_col=c_col, n_common_s1=int(len(ids)), two_pipeline_f05=two)
    (config.WORK_DIR / out_name).write_text(json.dumps(out, indent=2))
    print(f"\nBEST w(A,B,C)={best}: F0.5 {res[best][0]:.5f} vs current A+B (0.75/0.25) {two:.5f} on the same S1 "
          f"(gain {res[best][0] - two:+.5f}) -> {out_name}")


def run_test(a_probs, b_file, c_file, decision, out_dir):
    t0 = time.time()
    dec = json.loads((config.WORK_DIR / decision).read_text())
    s1, t = load_split("test", ["id"])
    nt = np.int64(len(t))
    s1_ix, t_ix = pd.Index(s1["id"]), pd.Index(t["id"])
    c = pd.read_parquet(config.WORK_DIR / "test_cands.parquet", columns=["s1", "t"])
    pa = np.load(config.WORK_DIR / a_probs)
    assert len(pa) == len(c), f"{a_probs} does not match test_cands.parquet"
    A = pd.Series(pa, index=c["s1"].to_numpy(np.int64) * nt + c["t"].to_numpy(np.int64)).groupby(level=0).max()
    del c, pa
    series = {"A": A}
    for k, f in (("B", b_file), ("C", c_file)):
        d = pd.read_csv(f, sep="\t")
        series[k] = keyed(s1_ix, t_ix, nt, d.iloc[:, 0], d.iloc[:, 1], d.iloc[:, 2])
        print(f"  {k}: {len(series[k]):,} pairs from {f}", flush=True)
    m = pd.concat(series, axis=1)
    p = combine(m, dec["w"])
    keys = m.index.to_numpy(np.int64)
    si, ti = keys // nt, keys % nt
    keep = apply_rule(si, ti, p, dec)
    out = config.PROJECT_ROOT / out_dir
    out.mkdir(parents=True, exist_ok=True)
    s1_ids, t_ids = s1["id"].to_numpy(), t["id"].to_numpy()
    write_id_lists(out / "candidate_pairs.tsv", s1_ids, s1_ids[si], t_ids[ti], "candidate_entity_ids")
    res = write_id_lists(out / "matching_results.tsv", s1_ids, s1_ids[si[keep]], t_ids[ti[keep]], "matched_entity_ids")
    print(f"union {len(m):,} pairs, w={dec['w']}: {keep.sum():,} links, "
          f"{(res['matched_entity_ids'] == '').mean():.1%} empty -> {out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["val", "test"])
    ap.add_argument("--a", default="part3_stage2_ts.parquet")
    ap.add_argument("--a-probs", default="test_probs_stage2_ts_r2.npy")
    ap.add_argument("--b", required=True)
    ap.add_argument("--c", required=True)
    ap.add_argument("--c-col", default=None)
    ap.add_argument("--out", default="ensemble3_decision.json")
    ap.add_argument("--decision", default="ensemble3_decision.json")
    ap.add_argument("--out-dir", default="output_ens3")
    x = ap.parse_args()
    if x.mode == "val":
        run_val(x.a, x.b, x.c, x.c_col, x.out)
    else:
        run_test(x.a_probs, x.b, x.c, x.decision, x.out_dir)
