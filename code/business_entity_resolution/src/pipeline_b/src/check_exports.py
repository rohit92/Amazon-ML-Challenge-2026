"""Sanity checks for the ensemble exports (rows, distinct S1, p_final range, NaN, id existence,
fold equality, md5). Usage: python check_exports.py <export_dir> [v4_s1_folds.tsv]"""
import hashlib
import os
import sys

import numpy as np
import pandas as pd

DATA = os.environ.get("BER_DATA", "dataset")


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def ids(split, k):
    return set(pd.read_csv(os.path.join(DATA, split, f"{split}_source{k}.tsv"), sep="\t",
                           usecols=[0], dtype=str, quoting=3).iloc[:, 0])


def main():
    d = sys.argv[1]
    folds = sys.argv[2] if len(sys.argv) > 2 else None
    tp = next(os.path.join(d, f) for f in os.listdir(d) if f.endswith("_test_final.tsv.gz"))
    vp = next((os.path.join(d, f) for f in os.listdir(d) if f.endswith("_val_final.tsv.gz")), None)

    t = pd.read_csv(tp, sep="\t", dtype={"source1_entity_id": str, "candidate_entity_id": str})
    s1t = ids("test", 1)
    s23t = ids("test", 2) | ids("test", 3)
    p = t.p_final.values
    print(f"[TEST] {os.path.basename(tp)}")
    print(f"  columns {list(t.columns)}")
    print(f"  rows {len(t):,} | distinct source1_entity_id {t.source1_entity_id.nunique():,} "
          f"of {len(s1t):,} test S1 | candidates per S1 {len(t) / t.source1_entity_id.nunique():.2f}")
    print(f"  p_final min {np.nanmin(p):.6g} max {np.nanmax(p):.6g} | NaN {int(np.isnan(p).sum())}")
    print(f"  S1 ids not in test_source1: {int((~t.source1_entity_id.isin(s1t)).sum())} | "
          f"candidate ids not in test_source2/3: {int((~t.candidate_entity_id.isin(s23t)).sum())} | "
          f"duplicate pairs: {int(t.duplicated(['source1_entity_id', 'candidate_entity_id']).sum())}")
    print(f"  md5 {md5(tp)}  size {os.path.getsize(tp) / 1e6:.1f} MB")
    del t
    if vp:
        v = pd.read_csv(vp, sep="\t", dtype={"s1_id": str, "t_id": str})
        s1r = ids("train", 1)
        s23r = ids("train", 2) | ids("train", 3)
        q = v.p_final.values
        print(f"[VAL] {os.path.basename(vp)}")
        print(f"  columns {list(v.columns)}")
        print(f"  rows {len(v):,} | distinct s1_id {v.s1_id.nunique():,} | labels 1: {int(v.label.sum()):,}")
        print(f"  p_final min {np.nanmin(q):.6g} max {np.nanmax(q):.6g} | NaN {int(np.isnan(q).sum())}")
        print(f"  s1 ids not in train_source1: {int((~v.s1_id.isin(s1r)).sum())} | "
              f"t ids not in train_source2/3: {int((~v.t_id.isin(s23r)).sum())}")
        if folds and os.path.exists(folds):
            f = pd.read_csv(folds, sep="\t", dtype=str)
            mva = set(f.s1_id[f.fold == "mva"])
            vs = set(v.s1_id)
            print(f"  fold check vs {os.path.basename(folds)}: val S1 in mva {len(vs & mva):,} | "
                  f"val S1 outside mva {len(vs - mva):,} | mva S1 without candidates {len(mva - vs):,}")
        print(f"  md5 {md5(vp)}  size {os.path.getsize(vp) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
