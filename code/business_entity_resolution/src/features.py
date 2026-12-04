"""Step 3: pairwise features for (Source-1, candidate) pairs.

Families:
  * string similarity of names / skeletons / addresses (rapidfuzz, C++-fast, all cores)
  * address-number agreement (house numbers and PIN/ZIP codes are very strong evidence)
  * set overlap of numbers / name words / address words (extra, missing, common, Jaccard)
  * "family" counts: how many S2/S3 records share a record's exact core name + first address
    number. True copies of one business usually have such siblings (43.9% in train), look-alike
    distractor records almost never do (2.4%).
  * context features: how this candidate ranks among all candidates of its S1, and how this S1
    ranks among all S1s competing for the same candidate. Every S2/S3 record belongs to at most
    one S1 in the training data, so "is this the best S1 for this record?" is highly predictive.
"""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process
from rapidfuzz.distance import JaroWinkler, Levenshtein

import config

REC_COLS = ["id", "country", "name_clean", "name_core", "name_skel", "addr_clean", "addr_nums", "name_nonlatin"]

SET_FEATURES = ["num_common", "num_1only", "num_2only", "num_jacc", "zip_eq", "num_first_lev",
                "tok_common", "tok_extra", "tok_missing", "tok_jacc",
                "atok_common", "atok_extra", "atok_missing", "atok_jacc", "n_lev"]
FAMILY_FEATURES = ["fam_exact2", "fam_name2", "fam_addr2", "t_fam_exact1", "t_fam_name1", "t_fam_addr1",
                   "s1_name_dup"]
# v8: look-alike "neighbour" distractors sit on the same street with a NEARBY house number
# (26 vs 38 Edgewater Dr), while typos in true copies change digits arbitrarily (3247 vs 2937);
# and they swap/add a business word (Fetes -> College, + Holdings) unlike noise words (+ Center).
V8_FEATURE_LIST = ["hn_absdiff", "hn_reldiff", "hn_near", "hn_same_len",
                   "tok_ex_min", "tok_ex_max", "tok_ex_sum", "tok_mi_min", "tok_mi_max", "tok_mi_sum"]
TOKEN_STATS_PATH = config.WORK_DIR / "token_stats.json"

FEATURES = [
    "cos_name", "cos_addr", "cos_comb", "bits",
    "n_ratio", "n_tset", "n_tsort", "n_partial", "n_jw", "n_nospace", "n_full_ratio", "n_eq",
    "sk_ratio", "sk_tset",
    "a_ratio", "a_tset", "a_partial",
    "num_tset", "num_first_eq", "num_last_eq", "num_both",
    "len_n1", "len_n2", "len_a1", "len_a2", "a2_empty", "nonlatin2", "is_s3",
    "rank_comb", "rank_name", "rank_addr", "gap_comb", "gap_name", "gap_addr", "n_cand",
    "rrank_comb", "rgap_comb", "rn_cand", "rrank_name", "rrank_addr",
] + SET_FEATURES + FAMILY_FEATURES + (V8_FEATURE_LIST if config.V8_FEATURES else [])


def _key(df: pd.DataFrame, cols) -> pd.Series:
    k = df["country"].astype(str)
    for col in cols:
        k = k + "\x1f" + df[col].astype(str)
    return k


def add_record_stats(s1: pd.DataFrame, t: pd.DataFrame):
    """Per-record family counts (computed once per split over the whole S2/S3 table)."""
    for df in (s1, t):
        df["num1"] = df["addr_nums"].str.split(" ", n=1).str[0].fillna("")
    for name, cols in (("fam_exact", ["name_core", "num1"]), ("fam_name", ["name_core"]), ("fam_addr", ["addr_clean"])):
        kt = _key(t, cols)
        vc = kt.value_counts()
        t[name] = (kt.map(vc).to_numpy() - 1).astype(np.int32)          # siblings, excluding itself
        s1["t_" + name] = _key(s1, cols).map(vc).fillna(0).to_numpy(np.int32)
        if name == "fam_addr":                                            # empty address: undefined
            t.loc[t["addr_clean"] == "", name] = -1
            s1.loc[s1["addr_clean"] == "", "t_" + name] = -1
    k1 = _key(s1, ["name_core"])
    s1["s1_name_dup"] = (k1.map(k1.value_counts()).to_numpy() - 1).astype(np.int32)
    # Relative to the country's average: generic names make raw counts huge in some countries
    # (France: "Nantes Club", "Lille Ecole"), so a sibling there is much weaker evidence.
    if not config.RELATIVE_FAMILY:
        return
    for df, cols, ref in ((t, ["fam_exact", "fam_name", "fam_addr"], t),
                          (s1, ["t_fam_exact", "t_fam_name", "t_fam_addr"], t),
                          (s1, ["s1_name_dup"], s1)):
        for col in cols:
            base = col[2:] if col.startswith("t_") else col
            mean = ref[base].clip(lower=0).groupby(ref["country"], observed=True).mean()
            scale = df["country"].map(mean).astype(float).fillna(1.0).clip(lower=0.05).to_numpy()
            df[col] = np.where(df[col].to_numpy() < 0, -1.0, df[col].to_numpy() / scale).astype(np.float32)


def load_records(split: str):
    """S1 and S2/S3 record tables with everything the pair features need."""
    from blocking import load_split
    s1, t = load_split(split, REC_COLS)
    add_record_stats(s1, t)
    return s1, t


def _set_feats_chunk(args):
    """Worker: set-overlap features for a list of pairs (pure Python, run in parallel)."""
    n1, n2, a1, a2, u1, u2 = args
    out = np.empty((len(n1), len(SET_FEATURES)), dtype=np.float32)
    for i in range(len(n1)):
        A, B = set(u1[i].split()), set(u2[i].split())
        if A and B:
            com = len(A & B)
            za = {x for x in A if len(x) in (5, 6)}
            zb = {x for x in B if len(x) in (5, 6)}
            out[i, 0:6] = (com, len(A - B), len(B - A), com / len(A | B),
                           (1.0 if za & zb else 0.0) if za and zb else -1.0,
                           Levenshtein.distance(u1[i].split(" ", 1)[0], u2[i].split(" ", 1)[0]))
        else:
            out[i, 0:6] = (0, len(A), len(B), -1, -1, -1)
        TA, TB = set(n1[i].split()), set(n2[i].split())
        com = len(TA & TB)
        out[i, 6:10] = (com, len(TB - TA), len(TA - TB), com / max(len(TA | TB), 1))
        WA, WB = set(a1[i].split()), set(a2[i].split())
        com = len(WA & WB)
        out[i, 10:14] = (com, len(WB - WA), len(WA - WB), com / max(len(WA | WB), 1))
        out[i, 14] = Levenshtein.distance(n1[i], n2[i])
    return out


def build_token_stats(pairs_s1, pairs_t, y, s1: pd.DataFrame, t: pd.DataFrame, min_count: int = 5) -> dict:
    """Log-likelihood ratio (true link vs wrong candidate) of each word appearing as an EXTRA word
    (in the S2/S3 core name but not the S1's) or a MISSING word. Saved to TOKEN_STATS_PATH."""
    import collections
    import json
    pe, ne, pm, nm = (collections.Counter() for _ in range(4))
    n1 = s1["name_core"].to_numpy()[pairs_s1]
    n2 = t["name_core"].to_numpy()[pairs_t]
    for a, b, lab in zip(n1, n2, y):
        A, B = set(a.split()), set(b.split())
        if lab:
            pe.update(B - A)
            pm.update(A - B)
        else:
            ne.update(B - A)
            nm.update(A - B)
    n_pos, n_neg = int(y.sum()), int(len(y) - y.sum())
    base = np.log((n_pos + 1) / (n_neg + 1))
    stats = {}
    for kind, pos, neg in (("e", pe, ne), ("m", pm, nm)):
        for tok in set(pos) | set(neg):
            if pos[tok] + neg[tok] >= min_count:
                stats[kind + ":" + tok] = round(float(np.log((pos[tok] + 1) / (neg[tok] + 1)) - base), 4)
    TOKEN_STATS_PATH.write_text(json.dumps(stats))
    print(f"token stats: {len(stats):,} words from {len(y):,} pairs -> {TOKEN_STATS_PATH}", flush=True)
    return stats


_TOK_STATS = None


def _tok_feats_chunk(args):
    """Worker: word-swap likelihood features (min / max / sum over extra and missing words)."""
    global _TOK_STATS
    import json
    if _TOK_STATS is None:
        _TOK_STATS = json.loads(TOKEN_STATS_PATH.read_text()) if TOKEN_STATS_PATH.exists() else {}
    n1, n2 = args
    out = np.zeros((len(n1), 6), dtype=np.float32)
    nan3 = (np.nan, np.nan, np.nan)

    def agg(words, kind):
        """No differing words -> 0 (real evidence); only unknown words -> NaN (no evidence, e.g. a
        language absent from training), never a penalty for being unknown."""
        if not words:
            return 0.0, 0.0, 0.0
        known = [v for v in (_TOK_STATS.get(kind + w) for w in words) if v is not None]
        return (min(known), max(known), sum(known)) if known else nan3

    for i in range(len(n1)):
        A, B = set(n1[i].split()), set(n2[i].split())
        out[i, 0:3] = agg(B - A, "e:")
        out[i, 3:6] = agg(A - B, "m:")
    return out


_POOL = None


def _pool() -> ProcessPoolExecutor:
    """One spawn-based worker pool per process (spawn: safe next to LightGBM's OpenMP threads)."""
    global _POOL
    if _POOL is None:
        _POOL = ProcessPoolExecutor(max_workers=config.N_JOBS, mp_context=get_context("spawn"))
    return _POOL


def set_features(n1, n2, a1, a2, u1, u2) -> np.ndarray:
    step = max(1, len(n1) // (config.N_JOBS * 4) + 1)
    jobs = [(n1[i:i + step], n2[i:i + step], a1[i:i + step], a2[i:i + step], u1[i:i + step], u2[i:i + step])
            for i in range(0, len(n1), step)]
    parts = list(_pool().map(_set_feats_chunk, jobs))
    return np.vstack(parts) if parts else np.empty((0, len(SET_FEATURES)), dtype=np.float32)


def group_rank(group: np.ndarray, score: np.ndarray):
    """Within each group: 0-based rank by descending score, gap to the group max, group size."""
    order = np.lexsort((-score, group))
    g = group[order]
    start = np.r_[0, np.flatnonzero(g[1:] != g[:-1]) + 1]
    sizes = np.diff(np.r_[start, len(g)])
    first = np.repeat(start, sizes)
    rank = np.empty(len(g), dtype=np.int32)
    rank[order] = np.arange(len(g)) - first
    gmax = np.empty(len(g), dtype=np.float32)
    gmax[order] = np.repeat(score[order][start], sizes)
    size = np.empty(len(g), dtype=np.int32)
    size[order] = np.repeat(sizes, sizes)
    return rank, (gmax - score).astype(np.float32), size


def add_context_features(c: pd.DataFrame) -> pd.DataFrame:
    """Rank/gap features over the FULL candidate set (must run before any sub-sampling)."""
    s1, t = c["s1"].to_numpy(), c["t"].to_numpy()
    for col, tag in (("cos_comb", "comb"), ("cos_name", "name"), ("cos_addr", "addr")):
        sc = c[col].to_numpy()
        rank, gap, size = group_rank(s1, sc)
        c[f"rank_{tag}"], c[f"gap_{tag}"] = rank.astype(np.int16), gap
        if tag == "comb":
            c["n_cand"] = size.astype(np.int16)
        rrank, rgap, rsize = group_rank(t, sc)
        c[f"rrank_{tag}"] = rrank.astype(np.int16)
        if tag == "comb":
            c["rgap_comb"], c["rn_cand"] = rgap, rsize.astype(np.int16)
    return c


def _paired(scorer, a, b):
    return process.cpdist(a, b, scorer=scorer, workers=-1, dtype=np.float32)


def _first(s: pd.Series) -> np.ndarray:
    return s.str.split(" ", n=1).str[0].fillna("").to_numpy()


def _last(s: pd.Series) -> np.ndarray:
    return s.str.rsplit(" ", n=1).str[-1].fillna("").to_numpy()


def add_string_features(c: pd.DataFrame, s1: pd.DataFrame, t: pd.DataFrame) -> pd.DataFrame:
    """String-similarity features; s1/t are record tables indexed by the ints in c.s1 / c.t."""
    A = s1.iloc[c["s1"].to_numpy()].reset_index(drop=True)
    B = t.iloc[c["t"].to_numpy()].reset_index(drop=True)
    n1, n2 = A["name_core"].tolist(), B["name_core"].tolist()
    c["n_ratio"] = _paired(fuzz.ratio, n1, n2)
    c["n_tset"] = _paired(fuzz.token_set_ratio, n1, n2)
    c["n_tsort"] = _paired(fuzz.token_sort_ratio, n1, n2)
    c["n_partial"] = _paired(fuzz.partial_ratio, n1, n2)
    c["n_jw"] = _paired(JaroWinkler.normalized_similarity, n1, n2)
    c["n_nospace"] = _paired(fuzz.ratio, [x.replace(" ", "") for x in n1], [x.replace(" ", "") for x in n2])
    c["n_full_ratio"] = _paired(fuzz.ratio, A["name_clean"].tolist(), B["name_clean"].tolist())
    c["n_eq"] = (A["name_core"].to_numpy() == B["name_core"].to_numpy()).astype(np.int8)
    k1, k2 = A["name_skel"].tolist(), B["name_skel"].tolist()
    c["sk_ratio"] = _paired(fuzz.ratio, k1, k2)
    c["sk_tset"] = _paired(fuzz.token_set_ratio, k1, k2)
    a1, a2 = A["addr_clean"].tolist(), B["addr_clean"].tolist()
    c["a_ratio"] = _paired(fuzz.ratio, a1, a2)
    c["a_tset"] = _paired(fuzz.token_set_ratio, a1, a2)
    c["a_partial"] = _paired(fuzz.partial_ratio, a1, a2)

    u1, u2 = A["addr_nums"], B["addr_nums"]
    both = (u1.str.len().to_numpy() > 0) & (u2.str.len().to_numpy() > 0)
    c["num_tset"] = np.where(both, _paired(fuzz.token_set_ratio, u1.tolist(), u2.tolist()), -1).astype(np.float32)
    c["num_first_eq"] = np.where(both, _first(u1) == _first(u2), -1).astype(np.int8)
    c["num_last_eq"] = np.where(both, _last(u1) == _last(u2), -1).astype(np.int8)
    c["num_both"] = both.astype(np.int8)

    c["len_n1"] = A["name_core"].str.len().to_numpy(np.int16)
    c["len_n2"] = B["name_core"].str.len().to_numpy(np.int16)
    c["len_a1"] = A["addr_clean"].str.len().to_numpy(np.int16)
    c["len_a2"] = B["addr_clean"].str.len().to_numpy(np.int16)
    c["a2_empty"] = (c["len_a2"] == 0).astype(np.int8)
    c["nonlatin2"] = B["name_nonlatin"].to_numpy().astype(np.int8)
    c["is_s3"] = B["id"].str.startswith("S3-").to_numpy().astype(np.int8)

    sf = set_features(n1, n2, a1, a2, u1.tolist(), u2.tolist())
    for j, name in enumerate(SET_FEATURES):
        c[name] = sf[:, j]
    for name in ("fam_exact", "fam_name", "fam_addr"):
        c[name + "2"] = B[name].to_numpy()
        c["t_" + name + "1"] = A["t_" + name].to_numpy()
    c["s1_name_dup"] = A["s1_name_dup"].to_numpy()

    if config.V8_FEATURES:
        ha = pd.to_numeric(A["num1"].str.slice(0, 9), errors="coerce").to_numpy(dtype=np.float64)
        hb = pd.to_numeric(B["num1"].str.slice(0, 9), errors="coerce").to_numpy(dtype=np.float64)
        both_n = ~np.isnan(ha) & ~np.isnan(hb)
        d = np.abs(ha - hb)
        c["hn_absdiff"] = np.where(both_n, d, -1).astype(np.float32)
        c["hn_reldiff"] = np.where(both_n, d / np.maximum(np.maximum(ha, hb), 1), -1).astype(np.float32)
        c["hn_near"] = np.where(both_n, (d > 0) & (d <= 20), -1).astype(np.int8)
        c["hn_same_len"] = np.where(both_n, A["num1"].str.len().to_numpy() == B["num1"].str.len().to_numpy(),
                                    -1).astype(np.int8)
        step = max(1, len(n1) // (config.N_JOBS * 4) + 1)
        jobs = [(n1[i:i + step], n2[i:i + step]) for i in range(0, len(n1), step)]
        tf = np.vstack(list(_pool().map(_tok_feats_chunk, jobs))) if jobs else np.zeros((0, 6), np.float32)
        for j, name in enumerate(["tok_ex_min", "tok_ex_max", "tok_ex_sum", "tok_mi_min", "tok_mi_max", "tok_mi_sum"]):
            c[name] = tf[:, j]
    return c
