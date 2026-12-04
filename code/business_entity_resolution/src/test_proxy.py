"""Label-free comparison of runs on the TEST set (diagnostic, not needed to reproduce).

For each run folder it reports, per country: predicted links per S1, predicted singletons, and the
model's own uncertainty sum(p * (1 - p)) per S1. On our runs the leaderboard loss (1 - F0.5) was
~0.28-0.29 x this uncertainty on both validation and test, so a lower value is a (rough) sign of a
better leaderboard score, without spending a submission.

Usage: python test_proxy.py cache cache_v7 cache_v8      (folders relative to the project root)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import config
from blocking import load_split


def main(dirs):
    s1, _ = load_split("test", ["id", "country"])
    country = s1["country"].astype(str).to_numpy()
    rows = []
    for d in dirs:
        work = config.PROJECT_ROOT / d
        cands = work / "test_cands.parquet"
        if not cands.exists():
            print(f"{d}: no test_cands.parquet, skipped")
            continue
        c = pd.read_parquet(cands, columns=["s1"])
        for name in ("test_probs.npy", "test_probs_stage2.npy", "test_probs_stage2_override.npy"):
            path = work / name
            if not path.exists():
                continue
            p = np.load(path)
            if len(p) != len(c):
                print(f"{d}/{name}: length mismatch, skipped")
                continue
            g = pd.DataFrame({"s1": c["s1"].to_numpy(), "u": p * (1 - p), "e": p}).groupby("s1").sum()
            g["country"] = country[g.index]
            for ctry, x in g.groupby("country"):
                rows.append({"run": f"{d}/{name.replace('test_probs', 'p').replace('.npy', '')}", "country": ctry,
                             "uncertainty": x["u"].mean(), "expected_links": x["e"].mean()})
            rows.append({"run": f"{d}/{name.replace('test_probs', 'p').replace('.npy', '')}", "country": "ALL",
                         "uncertainty": g["u"].mean(), "expected_links": g["e"].mean()})
    out = pd.DataFrame(rows).pivot(index="run", columns="country", values="uncertainty").round(4)
    print("mean uncertainty sum(p(1-p)) per S1 on TEST (lower is better):")
    print(out.to_string())


if __name__ == "__main__":
    main(sys.argv[1:] or ["cache"])
