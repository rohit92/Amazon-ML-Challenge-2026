"""Head-to-head comparison with another pipeline's validation predictions, and ensemble tuning.

Uses the S1 entities that are held out in BOTH pipelines: our part 3 (never seen by our stage 1,
stage 2 or cross-encoder) intersected with the other pipeline's validation S1 set. On exactly those
entities it reports macro F0.5 (plain, and with wrong links to distractor records counted
W_DISTRACTOR times, as on the test set) for ours, theirs, and weighted averages of both, over the
union of both candidate sets (a pair missing from one side takes the other side's probability).

Usage: python compare_ensemble.py OTHER_VAL.tsv.gz [--ours part3_stage2.parquet] [--col q]
       OTHER_VAL: columns s1_id, t_id, <prob column>, label (their held-out predictions)
"""
import argparse
import json

import numpy as np
import pandas as pd

import config
from blocking import load_split
from decide import exclusive_best, f05_from_masks, tune
from evaluate import load_ground_truth_pairs
from train import PARAMS_PATH, distractor_mask

W_DISTRACTOR = 1.9


def main(other_path, ours_file, ours_col, their_col, out_name="ensemble_decision.json", empty_w=False):
    dec = json.loads(PARAMS_PATH.read_text())
    s1, t = load_split("train", ["id"])
    gt = load_ground_truth_pairs()
    lo = dec["train_frac"] + dec["valid_frac"]
    u = np.random.default_rng(config.SEED).random(len(s1))
    our_eval = pd.Index(s1["id"][(u >= lo) & (u < lo + 0.1)])

    theirs = pd.read_csv(other_path, sep="\t")
    their_col = their_col or [c for c in theirs.columns if c not in ("s1_id", "t_id", "label")][0]
    common = our_eval.intersection(pd.Index(theirs["s1_id"].unique()))
    print(f"S1 held out in both pipelines: {len(common):,}  (their prob column: {their_col})")

    ours = pd.read_parquet(config.WORK_DIR / ours_file)
    ours = pd.DataFrame({"s1_id": s1["id"].to_numpy()[ours["s1"].to_numpy()],
                         "t_id": t["id"].to_numpy()[ours["t"].to_numpy()], "p_ours": ours[ours_col].to_numpy()})
    ours = ours[ours["s1_id"].isin(common)]
    theirs = theirs[theirs["s1_id"].isin(common)].rename(columns={their_col: "p_theirs"})[["s1_id", "t_id", "p_theirs"]]
    m = ours.merge(theirs, on=["s1_id", "t_id"], how="outer")
    in_both = m["p_ours"].notna() & m["p_theirs"].notna()
    print(f"pairs: ours {len(ours):,} | theirs {len(theirs):,} | union {len(m):,} | in both {in_both.sum():,}")

    # labels, distractor weights, true-link counts on the common S1 set
    key = set(zip(gt["s1_id"], gt["t_id"]))
    y = np.fromiter(((a, b) in key for a, b in zip(m["s1_id"], m["t_id"])), dtype=np.int8, count=len(m))
    dist_ids = set(t["id"][distractor_mask(t, gt)])
    is_dist = m["t_id"].isin(dist_ids).to_numpy()
    w = np.where((y == 0) & is_dist, W_DISTRACTOR, 1.0)
    s1_codes, s1_uni = pd.factorize(m["s1_id"])
    t_codes, _ = pd.factorize(m["t_id"])
    ids = pd.Index(common)
    n_true_all = gt.groupby("s1_id").size().reindex(ids, fill_value=0).to_numpy()
    # f05_from_masks expects S1 codes aligned with n_true: re-code S1 against `ids`
    s1_idx = ids.get_indexer(m["s1_id"])
    ev = np.ones(len(ids), dtype=bool)
    recall_ceiling = {name: m.loc[m[col].notna(), ["s1_id", "t_id"]] for name, col in (("ours", "p_ours"), ("theirs", "p_theirs"))}
    gtc = gt[gt["s1_id"].isin(common)]
    for name, cand in recall_ceiling.items():
        hit = gtc.merge(cand, on=["s1_id", "t_id"])
        print(f"  candidate recall ({name}): {len(hit) / max(len(gtc), 1):.4f}")

    results = {}
    for wo in (1.0, 0.75, 0.6, 0.5, 0.4, 0.25, 0.0):
        po, pt = m["p_ours"].to_numpy(), m["p_theirs"].to_numpy()
        if wo == 1.0:
            p = np.where(np.isnan(po), 0.0, po)        # ours alone
        elif wo == 0.0:
            p = np.where(np.isnan(pt), 0.0, pt)        # theirs alone
        else:
            p = np.where(np.isnan(po), pt, np.where(np.isnan(pt), po, wo * po + (1 - wo) * pt))
        p = p.astype(np.float32)
        print(f"\n--- w_ours = {wo} ---", flush=True)
        d = tune(s1_idx, t_codes, y, p, n_true_all, ev, log=lambda *_: None, w=w)
        plain = f05_from_masks(s1_idx, y, apply_mask(s1_idx, t_codes, p, d), n_true_all, ev)
        print(f"weighted F0.5 {d['valid_f05']:.5f} | plain F0.5 {plain:.5f} | rule {d}", flush=True)
        results[wo] = d
    best_w = max(results, key=lambda k: results[k]["valid_f05"])
    best = dict(results[best_w], w_ours=best_w, n_common_s1=int(len(ids)))
    if empty_w:
        # separate weight for pairs whose S2/S3 record has no address (see stage2.py TSIDE_FEATURES)
        _, t_addr = load_split("train", ["id", "addr"])
        empty_ids = t_addr["id"][t_addr["addr"].fillna("").str.strip() == ""]
        is_empty = m["t_id"].isin(empty_ids).to_numpy()
        po, pt = m["p_ours"].to_numpy(), m["p_theirs"].to_numpy()
        print(f"\npairs with an address-less record: {is_empty.sum():,}", flush=True)
        for we in (0.75, 0.9, 1.0):
            if we == best_w:
                continue
            wv = np.where(is_empty, we, best_w)
            p = np.where(np.isnan(po), pt, np.where(np.isnan(pt), po, wv * po + (1 - wv) * pt)).astype(np.float32)
            d = tune(s1_idx, t_codes, y, p, n_true_all, ev, log=lambda *_: None, w=w)
            print(f"--- w_ours={best_w}, w_empty={we}: weighted F0.5 {d['valid_f05']:.5f} | rule {d}", flush=True)
            if d["valid_f05"] > best["valid_f05"]:
                best = dict(d, w_ours=best_w, w_empty=we, n_common_s1=int(len(ids)))
    out = config.WORK_DIR / out_name
    out.write_text(json.dumps(best, indent=2))
    print(f"\nBEST: w_ours={best_w} w_empty={best.get('w_empty', best_w)}  weighted F0.5 {best['valid_f05']:.5f}  -> {out}")


def apply_mask(s1_idx, t_codes, p, d):
    from decide import apply_rule
    return apply_rule(s1_idx, t_codes, p, d)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("other")
    ap.add_argument("--ours", default="part3_stage2.parquet", help="file in WORK_DIR with s1, t and a probability column")
    ap.add_argument("--col", default="q", help="our probability column (q = stage 2, p = stage 1)")
    ap.add_argument("--their-col", default=None)
    ap.add_argument("--out", default="ensemble_decision.json", help="decision file written in WORK_DIR")
    ap.add_argument("--empty-w", action="store_true", help="also tune a separate weight for address-less records")
    a = ap.parse_args()
    main(a.other, a.ours, a.col, a.their_col, a.out, a.empty_w)
