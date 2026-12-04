"""Stage 1: load raw TSVs, learn native-script -> Latin dictionaries from train
ground truth, normalise every record, and write compact record tables.

Outputs (in BER_WORK):
    train_recs.pkl, test_recs.pkl   normalised records (row = global index)
    train_gt.npz                    true pairs (a = S1 idx, b = S2/S3 idx)
    train_split.npz                 disjoint S1 folds: enc (bi-encoder), mtr / mva (matcher)
    translit.json                   learned dictionaries
"""
import argparse
import json
import os
from collections import Counter, defaultdict
from multiprocessing import Pool

import numpy as np
import pandas as pd
from unidecode import unidecode

from common import (DATA, INDIC_RE, IN_STATES, PUNCT, NONALNUM_RE, load_split_raw, log,
                    norm_addr, norm_name, read_tsv, wpath)

_TD, _AD = {}, {}


def _init(td, ad):
    global _TD, _AD
    _TD, _AD = td, ad


def _work(chunk):
    out = []
    for n, a in zip(*chunk):
        nn, core, legal, dom = norm_name(n, _TD)
        an, nums = norm_addr(a, _AD)
        out.append((nn, core, legal, dom, an, " ".join(nums[:3])))
    return out


def normalise(recs, td, ad, workers):
    names, addrs = recs.business_name.tolist(), recs.business_address.tolist()
    ch = 20000
    chunks = [(names[i:i + ch], addrs[i:i + ch]) for i in range(0, len(names), ch)]
    res = []
    with Pool(workers, initializer=_init, initargs=(td, ad)) as pool:
        for i, r in enumerate(pool.imap(_work, chunks, chunksize=1)):
            res.extend(r)
            if i % 100 == 0:
                log(f"    normalised {len(res):,}/{len(names):,}")
    nn, core, legal, dom, an, nums = map(list, zip(*res))
    out = pd.DataFrame({
        "entity_id": recs.entity_id.values, "src": recs.src.values,
        "country": recs.country.astype("category").values,
        "name_n": nn, "name_core": core, "legal": legal,
        "dom": np.array(dom, np.int8), "addr_n": an, "nums": nums,
    })
    out["nat"] = recs.business_name.str.contains(INDIC_RE).astype(np.int8).values
    out["name_cmp"] = out.name_core.str.replace(" ", "", regex=False)
    num = out.nums.str.split(" ", n=3, expand=True).reindex(columns=range(3)).fillna("").astype(str)
    for j in range(3):
        col = pd.to_numeric(num[j].where(num[j].str.len().between(1, 9)), errors="coerce")
        out[f"n{j + 1}"] = col.fillna(-1).astype(np.int64).values
    out["n1s"] = np.where(out.n1 >= 0, out.n1.astype(str), "")
    out = out.drop(columns=["nums"])
    out["core_len"] = out.name_core.str.len().astype(np.int16)
    out["addr_len"] = out.addr_n.str.len().astype(np.int16)
    out["ntok_core"] = out.name_core.str.count(" ").add(1).astype(np.int8)
    return out


def gt_pairs(recs):
    gt = read_tsv(os.path.join(DATA, "train", "train_ground_truth.tsv"))
    m = gt.matched_entity_ids.str.strip()
    has = m != ""
    ex = pd.DataFrame({"s1": gt.source1_entity_id.values[has], "mid": m.values[has]})
    ex["mid"] = ex.mid.str.split(",")
    ex = ex.explode("mid")
    ex["mid"] = ex.mid.str.strip()
    ex = ex[ex.mid != ""]
    idx = pd.Index(recs.entity_id.values)
    a = idx.get_indexer(ex.s1.values)
    b = idx.get_indexer(ex.mid.values)
    ok = (a >= 0) & (b >= 0)
    return a[ok].astype(np.int64), b[ok].astype(np.int64)


def learn_dicts(raw, ga, gb, max_pairs=3_000_000, seed=0):
    """Learn native-script token -> Latin token (names) and native address segment ->
    state name, by majority vote over true pairs."""
    names = raw.business_name.values
    addrs = raw.business_address.values
    nat_name = raw.business_name.str.contains(INDIC_RE).values
    nat_addr = raw.business_address.str.contains(INDIC_RE).values
    rng = np.random.default_rng(seed)

    votes = defaultdict(Counter)
    sel = np.where(nat_name[gb] & ~nat_name[ga])[0]
    if len(sel) > max_pairs:
        sel = rng.choice(sel, max_pairs, replace=False)
    for i in sel:
        at = NONALNUM_RE.sub(" ", unidecode(names[ga[i]]).lower()).split()
        bt = [t.strip(PUNCT) for t in names[gb[i]].split()]
        bt = [t for t in bt if t]
        if len(at) != len(bt):
            continue
        for x, y in zip(bt, at):
            if INDIC_RE.search(x):
                votes[x][y] += 1
    tdict = {}
    for k, c in votes.items():
        (w, n), tot = c.most_common(1)[0], sum(c.values())
        if n >= 2 and n / tot >= 0.5:
            tdict[k] = w
    log(f"  name dictionary: {len(tdict):,} native tokens (from {len(sel):,} pairs)")

    states = set(IN_STATES)
    avotes = defaultdict(Counter)
    sel = np.where(nat_addr[gb])[0]
    if len(sel) > max_pairs:
        sel = rng.choice(sel, max_pairs, replace=False)
    for i in sel:
        st = {s.strip().lower() for s in addrs[ga[i]].split(",")} & states
        if len(st) != 1:
            continue
        st = st.pop()
        for seg in addrs[gb[i]].split(","):
            seg = seg.strip()
            if seg and INDIC_RE.search(seg):
                avotes[seg][st] += 1
    adict = {}
    for k, c in avotes.items():
        (w, n), tot = c.most_common(1)[0], sum(c.values())
        if n >= 3 and n / tot >= 0.5:
            adict[k] = w
    log(f"  address dictionary: {len(adict):,} native segments")
    return tdict, adict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=min(32, os.cpu_count() or 4))
    ap.add_argument("--n-mva", type=int, default=150_000, help="matcher validation S1 count")
    ap.add_argument("--n-mtr", type=int, default=450_000, help="matcher training S1 count")
    args = ap.parse_args()

    log("loading train")
    raw = load_split_raw("train")
    ga, gb = gt_pairs(raw)
    log(f"  gt pairs: {len(ga):,}")
    tdict, adict = learn_dicts(raw, ga, gb)
    with open(wpath("translit.json"), "w", encoding="utf-8") as f:
        json.dump({"names": tdict, "addr": adict}, f, ensure_ascii=False)

    log("normalising train")
    recs = normalise(raw, tdict, adict, args.workers)
    del raw
    recs.to_pickle(wpath("train_recs.pkl"))
    np.savez(wpath("train_gt.npz"), a=ga, b=gb)

    s1 = np.where(recs.src.values == 1)[0]
    perm = np.random.default_rng(42).permutation(s1)
    mva = np.sort(perm[:args.n_mva])
    mtr = np.sort(perm[args.n_mva:args.n_mva + args.n_mtr])
    enc = np.sort(perm[args.n_mva + args.n_mtr:])
    np.savez(wpath("train_split.npz"), mva=mva, mtr=mtr, enc=enc)
    log(f"  S1 folds: enc={len(enc):,} mtr={len(mtr):,} mva={len(mva):,}")
    ex = recs.sample(min(8, len(recs)), random_state=1)
    for _, r in ex.iterrows():
        log(f"  e.g. [{r.name_n}] core=[{r.name_core}] | [{r.addr_n}] n1={r.n1}")
    del recs

    log("loading + normalising test")
    raw = load_split_raw("test")
    recs = normalise(raw, tdict, adict, args.workers)
    recs.to_pickle(wpath("test_recs.pkl"))
    log(f"done. countries in test: {recs.country.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
