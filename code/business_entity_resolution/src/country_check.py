"""Label-free per-country check of the A+B ensemble on TEST.

Train has 3.46 true links per S1 in BOTH US and India (26% distractors); the test count of
address-less records (almost all true copies) gives about the same for every test country. Our
ensemble links ~98% of that in US / India but clearly less in France (no French labels anywhere, so
both pipelines are less confident there). This prints, per country, links per S1 and the
distribution of the number of links per S1 next to the train truth, and what a France-only shift of
the probabilities in logit space (p -> sigmoid(logit p + delta)) does to France's link count.
With --delta it writes a submission where only France's pairs are shifted.

Usage: python country_check.py B_TEST.tsv.gz [--ours-probs test_probs_stage2_r2.npy] [--decision ensemble_decision.json]
                               [--delta 0.5 --out-dir output_frshift]
"""
import argparse
import json

import numpy as np
import pandas as pd

import config
from blocking import load_split
from decide import apply_rule, write_id_lists
from empty_check import union
from evaluate import load_ground_truth_pairs

DELTAS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5)


def shift(p, delta):
    z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    return (1 / (1 + np.exp(-(z + delta)))).astype(np.float32)


def dist(counts):
    c = np.minimum(counts, 6)
    return " ".join(f"{k}{'+' if k == 6 else ''}:{(c == k).mean():.3f}" for k in range(7))


def main(b_test, ours_probs, decision, delta, out_dir):
    ens = json.loads((config.WORK_DIR / decision).read_text())
    # train truth per country
    s1tr, _ = load_split("train", ["id", "country"])
    gt = load_ground_truth_pairs()
    n_tr = gt.groupby("s1_id").size().reindex(s1tr["id"], fill_value=0).to_numpy()
    ctr = s1tr["country"].astype(str).to_numpy()
    print("TRAIN truth: links per S1 | distribution of links per S1")
    for cn in sorted(set(ctr)):
        m = ctr == cn
        print(f"  {cn:6s} {n_tr[m].mean():.3f} | {dist(n_tr[m])}")

    s1, t = load_split("test", ["id", "country"])
    t["addr"] = load_split("test", ["addr"])[1]["addr"]
    nt = np.int64(len(t))
    c = pd.read_parquet(config.WORK_DIR / "test_cands.parquet", columns=["s1", "t"])
    po = np.load(config.WORK_DIR / ours_probs)
    assert len(po) == len(c), f"{ours_probs} does not match test_cands.parquet"
    ours = pd.Series(po, index=c["s1"].to_numpy(np.int64) * nt + c["t"].to_numpy(np.int64)).groupby(level=0).max()
    th = pd.read_csv(b_test, sep="\t")
    ka = pd.Index(s1["id"]).get_indexer(th.iloc[:, 0]).astype(np.int64)
    kb = pd.Index(t["id"]).get_indexer(th.iloc[:, 1]).astype(np.int64)
    good = (ka >= 0) & (kb >= 0)
    theirs = pd.Series(th.iloc[:, 2].to_numpy()[good], index=ka[good] * nt + kb[good]).groupby(level=0).max()
    del c, po, th
    keys, p = union(ours, theirs, ens["w_ours"], t, nt, ens)
    si, ti = keys // nt, keys % nt
    keep = apply_rule(si, ti, p, ens)
    cs = s1["country"].astype(str).to_numpy()
    n_te = np.bincount(si[keep], minlength=len(s1))
    print("\nTEST ensemble: links per S1 | distribution | pairs with 0.2 <= p < 0.625 per S1")
    pc = cs[si]
    for cn in sorted(set(cs)):
        m = cs == cn
        gray = ((p >= 0.2) & (p < 0.625) & (pc == cn)).sum() / m.sum()
        print(f"  {cn:6s} {n_te[m].mean():.3f} | {dist(n_te[m])} | {gray:.3f}")

    fr = pc == "France"
    sf, tf, pf = si[fr], ti[fr], p[fr]
    nfr = (cs == "France").sum()
    print("\nFrance-only logit shift (US / India unchanged):")
    for d in DELTAS:
        k = apply_rule(sf, tf, shift(pf, d), ens)
        print(f"  delta {d:4.2f}: France links per S1 {k.sum() / nfr:.3f} | {dist(np.bincount(sf[k], minlength=len(s1))[cs == 'France'])}",
              flush=True)

    if delta is not None:
        p2 = p.copy()
        p2[fr] = shift(pf, delta)
        keep2 = apply_rule(si, ti, p2, ens)
        out = config.PROJECT_ROOT / out_dir
        out.mkdir(parents=True, exist_ok=True)
        s1_ids, t_ids = s1["id"].to_numpy(), t["id"].to_numpy()
        write_id_lists(out / "candidate_pairs.tsv", s1_ids, s1_ids[si], t_ids[ti], "candidate_entity_ids")
        res = write_id_lists(out / "matching_results.tsv", s1_ids, s1_ids[si[keep2]], t_ids[ti[keep2]],
                             "matched_entity_ids")
        changed = (keep2 != keep).sum()
        print(f"\nwritten with France delta {delta}: {keep2.sum():,} links (was {keep.sum():,}, {changed:,} pairs changed), "
              f"{(res['matched_entity_ids'] == '').mean():.1%} empty -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("b_test")
    ap.add_argument("--ours-probs", default="test_probs_stage2_r2.npy")
    ap.add_argument("--decision", default="ensemble_decision.json")
    ap.add_argument("--delta", type=float, default=None)
    ap.add_argument("--out-dir", default="output_frshift")
    a = ap.parse_args()
    main(a.b_test, a.ours_probs, a.decision, a.delta, a.out_dir)
