"""Step 2: candidate generation (blocking).

For every country label (open set — whatever strings appear in the data) we build TF-IDF
representations of each record and retrieve the most similar pairs with sparse top-K products:

    name : core-name words + phonetic-skeleton words + char 4-grams   (S1 -> top K)
    addr : address words + adjacent word pairs                         (S1 -> top K)
    comb : name and address vectors concatenated                       (S1 -> top K)
    rev  : comb, but searched from each S2/S3 record to its top S1s    (T  -> top K_REV)

The union of the enabled lists is the candidate set. On a 5% US sample the passes gave
(recall / candidates per S1): rev 0.954/9.3, addr+rev 0.976/25.7, addr+comb+rev 0.988/49.3,
all four 0.988/51.8 — "name" adds nothing on top of the others, and "comb" (S1 side) costs
far more time than the others, so the default is addr + rev. Matches never cross countries in the training
data, so restricting the search to the same country loses nothing and is much faster.

Usage: python blocking.py train|test [--sample FRAC] [--country LABEL] [--max-df F]
"""
import argparse
import gc
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.preprocessing import normalize as l2_normalize

import config
from vectorize import hash_counts, rowwise_cosine, tfidf

FWD_PASSES = {"addr": 20}          # S1 -> T passes and their K; add "comb": 30 / "name": 20 to widen
K_REV = 4                          # T -> S1 pass (name + address)
K_REV_NAME = 0                     # T -> S1 pass on the name alone (helps S2/S3 records with no address)
# Train-only: S1 rows hidden from the universe ("ghosts") so that, as in the test set, ~40% of
# S2/S3 records have no S1 to match (train: 4.7 S2/S3 records per S1, test: 5.8).
GHOST_PATH = config.WORK_DIR / "train_ghost_s1.npy"
W_NAME, W_ADDR = 0.6, 0.4
PASS_BITS = {"name": 1, "addr": 2, "comb": 4, "rev": 8, "rev_name": 16}


def part_path(split, source):
    return config.WORK_DIR / f"{split}_s{source}.parquet"


def load_split(split: str, columns=None):
    """Source-1 table and the concatenated Source-2 + Source-3 table ("targets")."""
    s1 = pd.read_parquet(part_path(split, 1), columns=columns)
    t = pd.concat([pd.read_parquet(part_path(split, s), columns=columns) for s in (2, 3)], ignore_index=True)
    return s1, t


def topk(A: sp.csr_matrix, BT: sp.csr_matrix, k: int, chunk: int = 100_000):
    """Row-wise top-k of A @ BT, returned as (row, col) int32 arrays."""
    # Imported here, not at module level: train.py / predict.py import this module for
    # load_split(), and loading sparse_dot_topn's OpenMP runtime next to LightGBM's in one
    # process hangs/crashes (two OpenMP runtimes).
    from sparse_dot_topn import sp_matmul_topn

    # Hand the C++ kernel canonical CSR (the diag-scaling in tfidf() leaves indices unsorted).
    A, BT = A.tocsr(), BT.tocsr()
    A.sort_indices()
    BT.sort_indices()
    rows, cols = [], []
    for s in range(0, A.shape[0], chunk):
        C = sp_matmul_topn(A[s:s + chunk], BT, top_n=k, threshold=0.05, n_threads=config.MATMUL_THREADS).tocoo()
        rows.append(C.row.astype(np.int32) + s)
        cols.append(C.col.astype(np.int32))
    return np.concatenate(rows), np.concatenate(cols)


def block_country(s1c: pd.DataFrame, tc: pd.DataFrame, query_mask: np.ndarray, pool,
                  max_df: float) -> pd.DataFrame:
    """Candidates for one country. Returns local (row-in-s1c, row-in-tc) pairs + cosines."""
    n1 = len(s1c)
    t0 = time.time()
    name_txt = (pd.concat([s1c["name_core"], tc["name_core"]]) + "|" +
                pd.concat([s1c["name_skel"], tc["name_skel"]])).tolist()
    Xn = tfidf(hash_counts(name_txt, "name", pool), max_df=max_df)
    del name_txt
    addr_txt = pd.concat([s1c["addr_clean"], tc["addr_clean"]]).tolist()
    Xa = tfidf(hash_counts(addr_txt, "addr", pool), max_df=max_df)
    del addr_txt
    Xc = l2_normalize(sp.hstack([Xn * W_NAME, Xa * W_ADDR], format="csr")).astype(np.float32)
    print(f"    vectors ready: name nnz/row={Xn.nnz / Xn.shape[0]:.1f} addr nnz/row={Xa.nnz / Xa.shape[0]:.1f} "
          f"({time.time() - t0:.0f}s)", flush=True)

    q = np.flatnonzero(query_mask)
    found = []
    mats = {"name": Xn, "addr": Xa, "comb": Xc}
    for tag, k in FWD_PASSES.items():
        X = mats[tag]
        BT = X[n1:].T.tocsr()
        r, c = topk(X[:n1][q], BT, k)
        found.append(pd.DataFrame({"s1": q[r], "t": c, "bits": np.int8(PASS_BITS[tag])}))
        print(f"    pass {tag}: {len(r):,} pairs ({time.time() - t0:.0f}s)", flush=True)
        del BT
        gc.collect()
    if K_REV > 0:
        AT = Xc[:n1].T.tocsr()
        r, c = topk(Xc[n1:], AT, K_REV)            # rows = targets, cols = S1
        keep = query_mask[c]
        found.append(pd.DataFrame({"s1": c[keep], "t": r[keep], "bits": np.int8(PASS_BITS["rev"])}))
        print(f"    pass rev: {keep.sum():,} pairs ({time.time() - t0:.0f}s)", flush=True)
        del AT
    if K_REV_NAME > 0:
        AT = Xn[:n1].T.tocsr()
        r, c = topk(Xn[n1:], AT, K_REV_NAME)
        keep = query_mask[c]
        found.append(pd.DataFrame({"s1": c[keep], "t": r[keep], "bits": np.int8(PASS_BITS["rev_name"])}))
        print(f"    pass rev_name: {keep.sum():,} pairs ({time.time() - t0:.0f}s)", flush=True)
        del AT
    cand = pd.concat(found, ignore_index=True).groupby(["s1", "t"], as_index=False)["bits"].sum()
    cand["s1"] = cand["s1"].astype(np.int32)
    cand["t"] = cand["t"].astype(np.int32)
    cand["bits"] = cand["bits"].astype(np.int8)

    ia, ib = cand["s1"].to_numpy(), cand["t"].to_numpy()
    cand["cos_name"] = rowwise_cosine(Xn[:n1], Xn[n1:], ia, ib)
    cand["cos_addr"] = rowwise_cosine(Xa[:n1], Xa[n1:], ia, ib)
    cand["cos_comb"] = rowwise_cosine(Xc[:n1], Xc[n1:], ia, ib)
    print(f"    union + cosines: {len(cand):,} pairs ({time.time() - t0:.0f}s)", flush=True)
    return cand


def run(split: str, sample: float = 1.0, only_country=None, max_df: float = 0.005, drop_s1: float = 0.0):
    cols = ["id", "country", "name_core", "name_skel", "addr_clean"]
    s1, t = load_split(split, cols)
    rng = np.random.default_rng(config.SEED)
    query = rng.random(len(s1)) < sample
    active = np.ones(len(s1), dtype=bool)
    if split == "train":
        if drop_s1 > 0:
            active = np.random.default_rng(config.SEED + 1).random(len(s1)) >= drop_s1
            np.save(GHOST_PATH, ~active)
            print(f"ghost S1 rows hidden from the universe: {(~active).sum():,}", flush=True)
        elif GHOST_PATH.exists():
            GHOST_PATH.unlink()
    query &= active
    countries = sorted(set(s1["country"].astype(str)) | set(t["country"].astype(str)))
    if only_country:
        countries = [only_country]
        query &= (s1["country"] == only_country).to_numpy()
    out = []
    with ProcessPoolExecutor(max_workers=config.N_JOBS) as pool:
        for c in countries:
            t0 = time.time()
            si = np.flatnonzero((s1["country"] == c).to_numpy() & active)
            ti = np.flatnonzero((t["country"] == c).to_numpy())
            if len(si) == 0 or len(ti) == 0:
                continue
            cand = block_country(s1.iloc[si].reset_index(drop=True), t.iloc[ti].reset_index(drop=True),
                                 query[si], pool, max_df)
            cand["s1"] = si[cand["s1"].to_numpy()].astype(np.int32)
            cand["t"] = ti[cand["t"].to_numpy()].astype(np.int32)
            out.append(cand)
            print(f"  {c}: {len(si):,} S1 x {len(ti):,} T -> {len(cand):,} candidate pairs "
                  f"({time.time() - t0:.0f}s)", flush=True)
            gc.collect()
    return pd.concat(out, ignore_index=True), s1["id"][query]


def report(cand: pd.DataFrame, q_ids: pd.Series):
    """Recall of the candidate set against train ground truth, overall and per segment."""
    from evaluate import blocking_report, load_ground_truth_pairs
    gt = load_ground_truth_pairs()
    s1, t = load_split("train", ["id", "name_nonlatin", "addr_clean"])
    cand = cand.assign(s1_id=s1["id"].to_numpy()[cand["s1"].to_numpy()],
                       t_id=t["id"].to_numpy()[cand["t"].to_numpy()])
    print("union      :", blocking_report(cand, gt, q_ids))
    for tag, bit in PASS_BITS.items():
        if (cand["bits"] & bit).any():
            only = blocking_report(cand[(cand["bits"] & bit) > 0], gt, q_ids)["pair_recall"]
            without = blocking_report(cand[(cand["bits"] & ~bit) > 0], gt, q_ids)["pair_recall"]
            print(f"{tag:>8}: recall alone {only:.4f} | union without it {without:.4f}")
    nonlatin = set(t["id"][t["name_nonlatin"]])
    empty_addr = set(t["id"][t["addr_clean"] == ""])
    for label, ids in (("T name non-Latin", nonlatin), ("T address empty", empty_addr)):
        seg = gt[gt["t_id"].isin(ids)]
        r = blocking_report(cand, seg, q_ids)
        print(f"segment {label:<17}: recall {r['pair_recall']:.4f} (share of true links "
              f"{len(seg[seg['s1_id'].isin(q_ids)]) / max(len(gt[gt['s1_id'].isin(q_ids)]), 1):.1%})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("split", choices=["train", "test"])
    ap.add_argument("--sample", type=float, default=1.0, help="fraction of Source-1 queries (for quick experiments)")
    ap.add_argument("--country", default=None, help="run a single country label only (for quick experiments)")
    ap.add_argument("--max-df", type=float, default=0.005, help="drop terms found in more than this share of records")
    ap.add_argument("--fwd", default=",".join(f"{k}:{v}" for k, v in FWD_PASSES.items()),
                    help="S1->T passes as name:K list, e.g. addr:20,comb:30")
    ap.add_argument("--k-rev", type=int, default=K_REV, help="K of the T->S1 pass (0 disables it)")
    ap.add_argument("--drop-s1", type=float, default=0.0, help="train only: share of S1 rows hidden as ghosts")
    ap.add_argument("--k-rev-name", type=int, default=K_REV_NAME, help="K of the name-only T->S1 pass (0 = off)")
    args = ap.parse_args()
    FWD_PASSES = {k: int(v) for k, v in (x.split(":") for x in args.fwd.split(","))}
    K_REV = args.k_rev
    K_REV_NAME = args.k_rev_name
    print(f"passes: fwd={FWD_PASSES} rev={K_REV} rev_name={K_REV_NAME}", flush=True)
    t0 = time.time()
    cand, q_ids = run(args.split, args.sample, args.country, args.max_df, args.drop_s1)
    is_experiment = args.sample < 1.0 or args.country
    cand.to_parquet(config.WORK_DIR / f"{args.split}_cands{'_exp' if is_experiment else ''}.parquet", index=False)
    print(f"total {len(cand):,} pairs in {time.time() - t0:.0f}s")
    if args.split == "train":
        report(cand, q_ids)
