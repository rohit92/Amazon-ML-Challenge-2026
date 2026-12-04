"""Error analysis on the validation S1 entities (run after train.py or tune_decision.py).

Prints macro F0.5 per country / per segment, then random examples of
  * false positives  (predicted link that is wrong)          -> precision problems
  * false negatives  (true link among candidates, not taken) -> threshold / feature problems
  * blocking misses  (true link never became a candidate)    -> blocking problems

Usage: python analyze_errors.py [--n 15]
"""
import argparse
import json

import numpy as np
import pandas as pd

import config
from blocking import load_split
from decide import apply_rule, f05_from_masks
from evaluate import load_ground_truth_pairs
from train import PARAMS_PATH, VALID_PREDS_PATH, split_parts, true_link_counts

pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 60)


def show(title, df, s1, t, n, rng):
    print(f"\n=== {title}: {len(df):,} (showing {min(n, len(df))}) ===")
    if len(df) == 0:
        return
    d = df.iloc[rng.choice(len(df), size=min(n, len(df)), replace=False)]
    for _, r in d.iterrows():
        a, b = s1.iloc[int(r["s1"])], t.iloc[int(r["t"])]
        p = f"p={r['p']:.2f}" if "p" in r and not pd.isna(r["p"]) else ""
        print(f"[{a['country']}] {p}\n   S1 {a['name']!r:45} | {a['addr']!r}\n   {b['id'][:2]} {b['name']!r:45} | {b['addr']!r}")


def main(n: int):
    dec = json.loads(PARAMS_PATH.read_text())
    cols = ["id", "country", "name", "addr", "name_nonlatin"]
    s1, t = load_split("train", cols)
    gt = load_ground_truth_pairs()
    part = split_parts(len(s1), dec.get("train_frac", 0.2), dec.get("valid_frac", 0.1))
    va = pd.read_parquet(VALID_PREDS_PATH)
    s1a, ta, y, p = va["s1"].to_numpy(), va["t"].to_numpy(), va["y"].to_numpy(), va["p"].to_numpy()
    keep = apply_rule(s1a, ta, p, dec)
    n_true = true_link_counts(s1, gt)
    eval_mask = part == 1
    print(f"decision {dec}")
    print(f"overall valid macro F0.5: {f05_from_masks(s1a, y, keep, n_true, eval_mask):.4f}")
    country = s1["country"].astype(str).to_numpy()
    for c in sorted(set(country[eval_mask])):
        m = eval_mask & (country == c)
        print(f"  {c:8} F0.5 {f05_from_masks(s1a, y, keep, n_true, m):.4f}  ({m.sum():,} S1)")
    single = eval_mask & (n_true == 0)
    print(f"  singletons F0.5 {f05_from_masks(s1a, y, keep, n_true, single):.4f}  ({single.sum():,} S1)")

    rng = np.random.default_rng(0)
    show("FALSE POSITIVES", va[keep & (y == 0)], s1, t, n, rng)
    show("FALSE NEGATIVES (candidate, not taken)", va[~keep & (y == 1)], s1, t, n, rng)

    va_ids = s1["id"].to_numpy()[eval_mask]
    g = gt[gt["s1_id"].isin(va_ids)]
    gi = pd.Index(s1["id"]).get_indexer(g["s1_id"])
    gj = pd.Index(t["id"]).get_indexer(g["t_id"])
    have = set(zip(s1a.tolist(), ta.tolist()))
    missed = pd.DataFrame({"s1": gi, "t": gj})
    missed = missed[[(a, b) not in have for a, b in zip(missed["s1"], missed["t"])]]
    show("BLOCKING MISSES", missed, s1, t, n, rng)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=15)
    main(ap.parse_args().n)
