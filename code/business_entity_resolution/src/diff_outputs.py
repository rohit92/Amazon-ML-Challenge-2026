"""Eyeball the difference between two finished outputs: random S1 rows where output B ADDS a link that
A does not have, and rows where B REMOVES one of A's links (records printed as name | address).

Usage: python diff_outputs.py OUT_A OUT_B [--country France] [--n 12]      (folders relative to the project root)
"""
import argparse

import numpy as np
import pandas as pd

import config


def load(k):
    d = pd.read_csv(config.DATA_DIR / "test" / f"test_source{k}.tsv", sep="\t", dtype=str, keep_default_na=False)
    d.columns = ["id", "name", "addr", "country"]
    return d.set_index("id")


def main(a, b, country, n):
    s1 = load(1)
    t = pd.concat([load(2), load(3)])
    ma = pd.read_csv(config.PROJECT_ROOT / a / "matching_results.tsv", sep="\t", dtype=str, keep_default_na=False)
    mb = pd.read_csv(config.PROJECT_ROOT / b / "matching_results.tsv", sep="\t", dtype=str, keep_default_na=False)
    ids = ma.iloc[:, 0].to_numpy()
    la, lb = ma.iloc[:, 1].to_numpy(), mb.iloc[:, 1].to_numpy()
    sel = np.flatnonzero((la != lb) & (s1["country"].reindex(ids).to_numpy() == country))
    rows = []
    for i in sel:
        A = set(x for x in la[i].split(",") if x)
        B = set(x for x in lb[i].split(",") if x)
        rows.append((ids[i], sorted(B - A), sorted(A - B), sorted(A & B)))
    added = [r for r in rows if r[1]]
    removed = [r for r in rows if r[2]]
    print(f"{country}: {len(rows):,} S1 lists differ; {sum(len(r[1]) for r in rows):,} links added by {b}, "
          f"{sum(len(r[2]) for r in rows):,} removed")
    rec = lambda df, i: f"{df.at[i, 'name']} | {df.at[i, 'addr']}"
    rng = np.random.default_rng(3)
    for title, group, k in (("ADDED", added, 1), ("REMOVED", removed, 2)):
        print(f"\n=== links {title} by {b} ===")
        for j in rng.choice(len(group), min(n, len(group)), replace=False):
            r = group[j]
            print(f"S1: {rec(s1, r[0])}")
            for x in r[k]:
                print(f"   {title[:3]}: {rec(t, x)}")
            for x in r[3][:2]:
                print(f"   kept: {rec(t, x)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out_a")
    ap.add_argument("out_b")
    ap.add_argument("--country", default="France")
    ap.add_argument("--n", type=int, default=12)
    x = ap.parse_args()
    main(x.out_a, x.out_b, x.country, x.n)
