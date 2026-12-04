"""Side-by-side, label-free comparison of finished submission folders.

Per output and country: links per S1 and the distribution of links per S1 (train truth: 3.46 links per
S1, 0:5.6% 1:5.4% 2:17.0% 3:24.1% 4:21.9% 5:14.6% 6+:11.4%), the share of "must-belong" records
(short / brand, 96-99% true copies in train) that are linked, and how many S1 lists differ from the
first output. Nothing here uses test labels (there are none).

Usage: python compare_outputs.py OUT_A OUT_B [OUT_C ...]        (folders relative to the project root)
"""
import argparse

import numpy as np
import pandas as pd

import config
from type_check import record_types


def dist(counts):
    c = np.minimum(counts, 6)
    return " ".join(f"{k}{'+' if k == 6 else ''}:{(c == k).mean():.3f}" for k in range(7))


def main(outs):
    s1 = pd.read_csv(config.DATA_DIR / "test" / "test_source1.tsv", sep="\t", dtype=str, keep_default_na=False)
    ctry = s1.iloc[:, 3].to_numpy()
    t, typ = record_types("test")
    res = {}
    for o in outs:
        m = pd.read_csv(config.PROJECT_ROOT / o / "matching_results.tsv", sep="\t", dtype=str, keep_default_na=False)
        assert (m.iloc[:, 0].to_numpy() == s1.iloc[:, 0].to_numpy()).all(), f"{o}: S1 rows not in test order"
        res[o] = m.iloc[:, 1].to_numpy()
    base = res[outs[0]]
    for o in outs:
        lists = res[o]
        n = np.array([len(x.split(",")) if x else 0 for x in lists])
        linked = t["id"].isin(set(i for x in lists for i in x.split(",") if i)).to_numpy()
        print(f"\n=== {o}: {n.sum():,} links, {(lists != base).sum():,} S1 lists differ from {outs[0]}")
        for cn in ("US", "India", "France"):
            mk = ctry == cn
            tm = t["country"].to_numpy() == cn
            print(f"  {cn:6s} links/S1 {n[mk].mean():.3f} | {dist(n[mk])} | linked short "
                  f"{linked[tm & (typ == 'short')].mean():.3f} brand {linked[tm & (typ == 'brand')].mean():.3f} "
                  f"empty {linked[tm & (typ == 'empty')].mean():.3f} normal {linked[tm & (typ == 'normal')].mean():.3f}"
                  f" | lists differing {((lists != base) & mk).sum():,}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("outs", nargs="+")
    main(ap.parse_args().outs)
