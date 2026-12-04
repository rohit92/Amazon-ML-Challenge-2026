"""Final step: probability-level ensemble of two pipelines on the TEST set.

Candidates = union of both pipelines' candidate pairs. For a pair both pipelines scored,
p = w * p_ours + (1 - w) * p_theirs; a pair only one pipeline has keeps that pipeline's
probability. Then exclusive assignment (each S2/S3 record to its best S1) and a threshold,
both tuned with compare_ensemble.py on S1 entities held out in both pipelines.

Usage: python ensemble.py THEIR_TEST.tsv.gz [--decision ensemble_decision.json] [--their-col p_final]
                          [--out-dir output_ens]
       ours = test_cands.parquet + test_probs_stage2.npy in WORK_DIR; the weight and the decision rule
       come from ensemble_decision.json written by compare_ensemble.py
"""
import argparse
import json
import time

import numpy as np
import pandas as pd

import config
from blocking import load_split
from decide import apply_rule, write_id_lists
from prune import select


def main(their_path, decision, their_col, out_dir, ours_probs):
    t0 = time.time()
    dec = json.loads((config.WORK_DIR / decision).read_text())
    w = dec["w_ours"]
    print(f"ensemble rule: {dec}", flush=True)
    s1, t = load_split("test", ["id"])
    s1_ix, t_ix = pd.Index(s1["id"]), pd.Index(t["id"])
    nt = np.int64(len(t))

    c = pd.read_parquet(config.WORK_DIR / "test_cands.parquet", columns=["s1", "t"])
    po = np.load(config.WORK_DIR / ours_probs)
    assert len(po) == len(c), f"{ours_probs} does not match test_cands.parquet"
    # Pipeline A's matching models only score the stage-1 selection (prune.py); its other candidates
    # are non-matches (p = 0) and not part of the candidate set.
    sel = select(c["s1"].to_numpy(), np.load(config.WORK_DIR / "test_probs.npy"))
    po = np.where(sel, po, 0.0).astype(np.float32)
    ko = c["s1"].to_numpy(np.int64) * nt + c["t"].to_numpy(np.int64)
    ours = pd.Series(po, index=ko)
    ours = ours.groupby(level=0).max()
    ours_sel = pd.Series(sel, index=ko).groupby(level=0).max()

    th = pd.read_csv(their_path, sep="\t")
    their_col = their_col or th.columns[2]
    a = s1_ix.get_indexer(th.iloc[:, 0])
    b = t_ix.get_indexer(th.iloc[:, 1])
    bad = (a < 0) | (b < 0)
    if bad.any():
        print(f"WARNING: {bad.sum():,} of their pairs use ids not in the test set - dropped", flush=True)
    kt = a[~bad].astype(np.int64) * nt + b[~bad].astype(np.int64)
    theirs = pd.Series(th[their_col].to_numpy()[~bad], index=kt).groupby(level=0).max()
    print(f"pairs: ours {len(ours):,} | theirs {len(theirs):,} ({time.time() - t0:.0f}s)", flush=True)

    m = pd.concat({"o": ours, "t": theirs}, axis=1)
    o, tt = m["o"].to_numpy(), m["t"].to_numpy()
    keys = m.index.to_numpy(np.int64)
    ks, kt_ = keys // nt, keys % nt
    w_e = dec.get("w_empty", w)
    if w_e != w:                      # separate weight for records without an address
        addr = load_split("test", ["addr"])[1]["addr"].fillna("").str.strip().to_numpy()
        w = np.where(addr[kt_] == "", w_e, w)
        print(f"w_empty={w_e} for {(addr[kt_] == '').sum():,} pairs with an address-less record", flush=True)
    p = np.where(np.isnan(o), tt, np.where(np.isnan(tt), o, w * o + (1 - w) * tt)).astype(np.float32)
    print(f"union {len(m):,} pairs, in both {(~np.isnan(o) & ~np.isnan(tt)).sum():,}", flush=True)

    keep = apply_rule(ks, kt_, p, dec)
    s1_ids, t_ids = s1["id"].to_numpy(), t["id"].to_numpy()
    out = config.PROJECT_ROOT / out_dir
    out.mkdir(parents=True, exist_ok=True)
    # candidate_pairs.tsv = every pair a matching model scored: A's stage-1 selection + all of B's pairs
    cand = ours_sel.reindex(m.index, fill_value=False).to_numpy(dtype=bool) | ~np.isnan(tt)
    assert not (keep & ~cand).any(), "a kept pair is outside the candidate set"
    print(f"candidate pairs scored by the matching models: {cand.sum():,} ({cand.sum() / len(s1):.1f} per S1; "
          f"blocking union {len(p):,}, {len(p) / len(s1):.1f} per S1)", flush=True)
    write_id_lists(out / "candidate_pairs.tsv", s1_ids, s1_ids[ks[cand]], t_ids[kt_[cand]], "candidate_entity_ids")
    res = write_id_lists(out / "matching_results.tsv", s1_ids, s1_ids[ks[keep]], t_ids[kt_[keep]], "matched_entity_ids")
    np.save(out / "ensemble_probs.npy", p)
    print(f"done in {time.time() - t0:.0f}s: {keep.sum():,} links, "
          f"{(res['matched_entity_ids'] == '').mean():.1%} S1 predicted as singletons -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("theirs")
    ap.add_argument("--decision", default="ensemble_decision.json", help="in WORK_DIR, from compare_ensemble.py")
    ap.add_argument("--their-col", default=None)
    ap.add_argument("--out-dir", default="output_ens")
    ap.add_argument("--ours-probs", default="test_probs_stage2.npy")
    args = ap.parse_args()
    main(args.theirs, args.decision, args.their_col, args.out_dir, args.ours_probs)
