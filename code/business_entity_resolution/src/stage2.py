"""Step 5b: second-stage model on top of the stage-1 pair probabilities.

Stage 1 (train.py) scores every pair on its own. Stage 2 looks at each S1's whole candidate
list at once:
  * p-context : the pair's stage-1 p, its rank in the S1's list, best / second-best / sum of p
                in that list (the sum estimates how many true links the S1 has), p vs the best
  * agreement : similarity of this S2/S3 record to the S1's strongest *other* candidate. True
                copies of one business agree with each other; a look-alike neighbour business
                (same street, different house number or name) disagrees with them.

Data: stage 1 was trained on S1 part 0 only. Part 1 (its validation set, cached in
valid_preds.parquet) trains stage 2; a fresh held-out part 3 (from the unused S1 rows) evaluates
it and tunes the decision rule. The test set reuses test_probs.npy written by predict.py.

Usage: python stage2.py --prep     # only build (cached) stage-1 predictions for part 3
       python stage2.py            # train + evaluate stage 2 (uses score_ce.py output if present)
       python stage2.py --predict  # apply stage 2 to the test set, write both submission files
"""
import argparse
import json
import os
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process

import config
from blocking import GHOST_PATH, load_split
from decide import apply_rule, tune, write_id_lists
from evaluate import load_ground_truth_pairs
from features import FEATURES, REC_COLS, load_records, add_context_features
from predict import PROBS_PATH
from prune import select
from train import (MODEL_PATH, PARAMS_PATH, VALID_PREDS_PATH, distractor_mask, featurize, label_pairs, pair_weights,
                   true_link_counts)

# ER_S2_TAG (e.g. "_ts") keeps an experimental stage 2 next to the current one: its model, decision,
# part-3 predictions and test probabilities get the tag in their file names.
S2_TAG = os.environ.get("ER_S2_TAG", "")
S2_MODEL_PATH = config.WORK_DIR / f"stage2_model{S2_TAG}.txt"
S2_PARAMS_PATH = config.WORK_DIR / f"stage2_decision{S2_TAG}.json"
PART3_S2_PATH = config.WORK_DIR / f"part3_stage2{S2_TAG}.parquet"
PART3_PREDS_PATH = config.WORK_DIR / "part3_preds.parquet"
T_COLS = ["id", "name_core", "addr_clean", "addr_nums", "name_nonlatin"]

S2_FEATURES = ["p", "p_rank", "p_best", "p_second", "p_other", "p_sum", "p_n50", "p_rel", "p_gap", "n_list",
               "o_exists", "o_a_tset", "o_n_tset", "o_num_tset", "o_num_first_eq",
               "a2_empty", "nonlatin2", "is_s3"]
# Cross-encoder (score_ce.py) features; NaN for pairs the cross-encoder did not score.
CE_FEATURES = ["ce", "ce_rank", "ce_best", "ce_other", "ce_rel", "ce_gap"]
# Several cross-encoders can be used at once: ER_CE_SUFFIXES=",_v2" -> ce_*.npy and ce_*_v2.npy.
CE_SUFFIXES = os.environ.get("ER_CE_SUFFIXES", "").split(",")
# Support features (ER_S2_SUPPORT=1): the pair's S2/S3 record vs the S1's top-3 other confident
# candidates — true copies agree with each other (same house number, name, street); a look-alike
# neighbour business stands apart from them.
USE_SUPPORT = os.environ.get("ER_S2_SUPPORT", "0") == "1"
SUPPORT_FEATURES = ["sup_n", "sup_a_max", "sup_a_mean", "sup_n_max", "sup_hn_eq", "sup_hn_s1_agree", "hn_eq_s1"]
# Record-side features (ER_S2_TSIDE=1): how clearly this S1 stands out among ALL S1 candidates of the
# pair's S2/S3 record. Matters most for records without an address: in train 97.7% of them are a
# true copy of some S1 (distractors always have an address), so the S1 whose name clearly stands out
# for such a record is very likely its owner — the p-context above only looks along the S1's list.
USE_TSIDE = os.environ.get("ER_S2_TSIDE", "0") == "1"
TSIDE_FEATURES = ["t_mrg_name", "t_mrg_comb", "t_rank_name", "t_best_name", "t_nclose_name", "t_ncand"]
# Same-name twins (ER_S2_TWIN=1): within an S1's candidate list, the other records with the SAME core
# name as this one. Look-alike neighbours often repeat the name at another house number; the twin
# whose house number equals the S1's is the true copy.
USE_TWIN = os.environ.get("ER_S2_TWIN", "0") == "1"
TWIN_FEATURES = ["twin_n", "twin_pmax_other", "twin_rank", "twin_other_hn_eq", "twin_self_hn_eq"]


def ce_feature_names(sfx: str):
    return [f.replace("ce", "ce" + sfx, 1) for f in CE_FEATURES]


def ce_path(name, sfx=""):
    return config.WORK_DIR / f"ce_{name}{sfx}.npy"


def load_ce(name, n, sfx=""):
    """Cross-encoder scores aligned with a set's rows, or None if score_ce.py has not been run."""
    path = ce_path(name, sfx)
    if not path.exists():
        return None
    ce = np.load(path)
    assert len(ce) == n, f"{path} has {len(ce)} rows, expected {n} — rerun score_ce.py"
    return ce


def p_context(s1: np.ndarray, p: np.ndarray):
    """Per-pair features of the pair's S1 candidate list, plus the index of its 'other' pair
    (the best candidate of the same S1 that is not this pair; -1 if the list has one entry)."""
    order = np.lexsort((-p, s1))
    g, ps = s1[order], p[order]
    start = np.r_[0, np.flatnonzero(g[1:] != g[:-1]) + 1]
    sizes = np.diff(np.r_[start, len(g)])
    first = np.repeat(start, sizes)
    size_r = np.repeat(sizes, sizes)
    rank = np.arange(len(g)) - first
    second_pos = np.repeat(np.where(sizes > 1, start + 1, start), sizes)
    best = ps[first]
    second = np.where(size_r > 1, ps[second_pos], 0.0)
    other_pos = np.where(rank == 0, second_pos, first)
    other = np.where(size_r > 1, order[other_pos], -1)
    inv = np.empty_like(order)
    inv[order] = np.arange(len(order))
    f = {
        "p_rank": rank, "p_best": best, "p_second": second,
        "p_sum": np.repeat(np.add.reduceat(ps, start), sizes),
        "p_n50": np.repeat(np.add.reduceat((ps >= 0.5).astype(np.int32), start), sizes),
        "n_list": size_r,
    }
    f = {k: v[inv] for k, v in f.items()}
    f["p"] = p
    f["p_rel"] = p / np.maximum(f["p_best"], 1e-6)
    f["p_gap"] = f["p_best"] - p
    other = other[inv]
    f["p_other"] = np.where(other >= 0, p[np.maximum(other, 0)], 0.0)
    return f, other


def support_features(s1, t, p, trec, s1rec, df, p_floor=0.001, conf=0.5):
    """sup_*: compare the pair's record with the S1's top-3 other candidates that have p >= conf."""
    n = len(p)
    order = np.lexsort((-p, s1))
    g = s1[order]
    start = np.r_[0, np.flatnonzero(g[1:] != g[:-1]) + 1]
    sizes = np.diff(np.r_[start, len(g)])
    first = np.repeat(start, sizes)
    size_r = np.repeat(sizes, sizes)
    rank = np.arange(n) - first
    inv = np.empty_like(order)
    inv[order] = np.arange(n)
    nums_t = trec["addr_nums"].to_numpy()
    num1_t = pd.Series(nums_t).str.split(" ", n=1).str[0].fillna("").to_numpy()
    num1_s = pd.Series(s1rec["addr_nums"].to_numpy()).str.split(" ", n=1).str[0].fillna("").to_numpy()
    mine_num = num1_t[t]
    s1_num = num1_s[s1]
    todo = p >= p_floor
    a_sims, n_sims, hn_eq, s1_agree, confs = [], [], [], [], []
    for j in range(3):
        rr = j + (rank <= j)                                  # j-th best rank that is not the pair itself
        valid_sorted = rr < size_r
        other_sorted = np.where(valid_sorted, first + rr, 0)
        other = order[other_sorted][inv]                      # original index of that other pair
        ok = valid_sorted[inv] & todo
        cj = ok & (p[other] >= conf)
        idx = np.flatnonzero(cj)
        a = np.full(n, np.nan, np.float32)
        nm = np.full(n, np.nan, np.float32)
        if len(idx):
            ta, tb = t[idx], t[other[idx]]
            a[idx] = process.cpdist(trec["addr_clean"].to_numpy()[ta].tolist(), trec["addr_clean"].to_numpy()[tb].tolist(),
                                    scorer=fuzz.token_set_ratio, workers=-1, dtype=np.float32)
            nm[idx] = process.cpdist(trec["name_core"].to_numpy()[ta].tolist(), trec["name_core"].to_numpy()[tb].tolist(),
                                     scorer=fuzz.token_set_ratio, workers=-1, dtype=np.float32)
        on = num1_t[t[other]]
        e = np.where(cj & (mine_num != "") & (on != ""), (mine_num == on).astype(np.float32), np.nan)
        ag = np.where(cj & (s1_num != "") & (on != ""), (s1_num == on).astype(np.float32), np.nan)
        a_sims.append(a); n_sims.append(nm); hn_eq.append(e); s1_agree.append(ag); confs.append(cj)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            df["sup_n"] = np.sum(confs, axis=0).astype(np.float32)
            df["sup_a_max"] = np.nanmax(a_sims, axis=0)
            df["sup_a_mean"] = np.nanmean(a_sims, axis=0)
            df["sup_n_max"] = np.nanmax(n_sims, axis=0)
            df["sup_hn_eq"] = np.nansum(hn_eq, axis=0) + np.where(np.all(np.isnan(hn_eq), axis=0), np.nan, 0)
            df["sup_hn_s1_agree"] = np.nanmean(s1_agree, axis=0)
    df["hn_eq_s1"] = np.where((mine_num != "") & (s1_num != ""), (mine_num == s1_num).astype(np.float32), np.nan)
    df.loc[~todo, SUPPORT_FEATURES] = np.nan


def tside_table(split: str):
    """TSIDE_FEATURES for every pair of the split's FULL blocking candidate set (every S1 competes for
    each record, also in train where stage 2 itself only sees part 1 / part 3):
      t_mrg_name / t_mrg_comb  this pair's cosine minus the best cosine among the record's OTHER S1
                               candidates (> 0 only for the record's top S1)
      t_rank_name              rank of this S1 among the record's candidates by name cosine
      t_best_name              the record's best name cosine; t_nclose_name: candidates within 0.05 of it
      t_ncand                  number of S1 candidates of the record
    Returns (sorted int64 pair keys, key multiplier, {feature: values})."""
    c = pd.read_parquet(config.WORK_DIR / f"{split}_cands.parquet", columns=["s1", "t", "cos_name", "cos_comb"])
    t = c["t"].to_numpy().astype(np.int64)
    f = {}
    for col, tag in (("cos_name", "name"), ("cos_comb", "comb")):
        sc = c[col].to_numpy().astype(np.float32)
        order = np.lexsort((-sc, t))
        g, ss = t[order], sc[order]
        start = np.r_[0, np.flatnonzero(g[1:] != g[:-1]) + 1]
        sizes = np.diff(np.r_[start, len(g)])
        first = np.repeat(start, sizes)
        size_r = np.repeat(sizes, sizes)
        rank = np.arange(len(g)) - first
        best = ss[first]
        second = np.where(size_r > 1, ss[np.minimum(first + 1, len(g) - 1)], 0.0)
        mrg = ss - np.where(rank == 0, second, best)
        inv = np.empty_like(order)
        inv[order] = np.arange(len(order))
        f[f"t_mrg_{tag}"] = mrg[inv].astype(np.float32)
        if tag == "name":
            f["t_rank_name"] = rank[inv].astype(np.float32)
            f["t_best_name"] = best[inv].astype(np.float32)
            close = np.add.reduceat((ss >= best - 0.05).astype(np.int32), start)
            f["t_nclose_name"] = np.repeat(close, sizes)[inv].astype(np.float32)
            f["t_ncand"] = size_r[inv].astype(np.float32)
        del order, g, ss, first, size_r, rank, best, second, mrg, inv
    mult = np.int64(t.max() + 1)
    keys = c["s1"].to_numpy(np.int64) * mult + t
    if not (np.diff(keys) > 0).all():
        srt = np.argsort(keys, kind="stable")
        keys = keys[srt]
        f = {k: v[srt] for k, v in f.items()}
    return keys, mult, f


def tside_lookup(table, s1: np.ndarray, t: np.ndarray) -> pd.DataFrame:
    keys, mult, f = table
    assert t.max() < mult, "pairs use record indices outside the candidate file"
    q = s1.astype(np.int64) * mult + t.astype(np.int64)
    pos = np.minimum(np.searchsorted(keys, q), len(keys) - 1)
    found = keys[pos] == q
    assert found.mean() > 0.999, f"only {found.mean():.4f} of the pairs are in the candidate file"
    return pd.DataFrame({k: np.where(found, v[pos], np.nan).astype(np.float32) for k, v in f.items()})


def twin_features(s1: np.ndarray, t: np.ndarray, p: np.ndarray, trec: pd.DataFrame, s1rec: pd.DataFrame) -> pd.DataFrame:
    """TWIN_FEATURES per pair; NaN where the record has no core name."""
    core = trec["name_core"].fillna("").to_numpy()[t]
    code = pd.factorize(core)[0].astype(np.int64)
    g = s1.astype(np.int64) * (int(code.max()) + 1) + code
    order = np.lexsort((-p, g))
    gs = g[order]
    start = np.r_[0, np.flatnonzero(gs[1:] != gs[:-1]) + 1]
    sizes = np.diff(np.r_[start, len(gs)])
    first = np.repeat(start, sizes)
    size_r = np.repeat(sizes, sizes)
    rank = np.arange(len(gs)) - first
    ps = p[order]
    best = ps[first]
    second = np.where(size_r > 1, ps[np.minimum(first + 1, len(gs) - 1)], -1.0)
    other_max = np.where(rank == 0, second, best)
    n1 = s1rec["addr_nums"].fillna("").str.split(" ", n=1).str[0].to_numpy()
    n2 = trec["addr_nums"].fillna("").str.split(" ", n=1).str[0].to_numpy()
    eq = ((n2[t] == n1[s1]) & (n2[t] != "")).astype(np.int32)
    eq_s = eq[order]
    eq_sum = np.repeat(np.add.reduceat(eq_s, start), sizes)
    inv = np.empty_like(order)
    inv[order] = np.arange(len(order))
    out = pd.DataFrame({
        "twin_n": (size_r - 1)[inv].astype(np.float32),
        "twin_pmax_other": other_max[inv].astype(np.float32),
        "twin_rank": rank[inv].astype(np.float32),
        "twin_other_hn_eq": ((eq_sum - eq_s) > 0)[inv].astype(np.float32),
        "twin_self_hn_eq": eq.astype(np.float32),
    })
    out.loc[core == "", TWIN_FEATURES] = np.nan
    return out


def stage2_features(s1: np.ndarray, t: np.ndarray, p: np.ndarray, trec: pd.DataFrame, ce=None,
                    s1rec: pd.DataFrame = None, ces: dict = None) -> pd.DataFrame:
    """All stage-2 features for pairs (s1[k], t[k]) with stage-1 probability p[k].

    ce: one cross-encoder score array (legacy); ces: {suffix: scores} for several cross-encoders.
    s1rec: needed for the support features (ER_S2_SUPPORT=1)."""
    f, other = p_context(s1, p)
    df = pd.DataFrame({k: np.asarray(v, dtype=np.float32) for k, v in f.items()})
    if ces is None:
        ces = {} if ce is None else {"": ce}
    for sfx, sc in ces.items():
        scored = ~np.isnan(sc)
        g, _ = p_context(s1, np.where(scored, sc, -1.0).astype(np.float32))
        names = ce_feature_names(sfx)
        df[names[0]] = sc
        for src, dst in zip(("p_rank", "p_best", "p_other", "p_rel", "p_gap"), names[1:]):
            df[dst] = np.where(scored, g[src], np.nan).astype(np.float32)
    if len(ces) > 1:
        df["ce_mean"] = np.nanmean(np.vstack(list(ces.values())), axis=0).astype(np.float32)
    if USE_SUPPORT and s1rec is not None:
        support_features(s1, t, p, trec, s1rec, df)
    has = other >= 0
    ti, to = t, t[np.maximum(other, 0)]

    def paired(col, scorer):
        a, b = trec[col].to_numpy()[ti], trec[col].to_numpy()[to]
        return process.cpdist(a.tolist(), b.tolist(), scorer=scorer, workers=-1, dtype=np.float32)

    nums = trec["addr_nums"].to_numpy()
    both_nums = (pd.Series(nums[ti]).str.len().to_numpy() > 0) & (pd.Series(nums[to]).str.len().to_numpy() > 0)
    df["o_exists"] = has.astype(np.float32)
    df["o_a_tset"] = np.where(has, paired("addr_clean", fuzz.token_set_ratio), -1)
    df["o_n_tset"] = np.where(has, paired("name_core", fuzz.token_set_ratio), -1)
    df["o_num_tset"] = np.where(has & both_nums, paired("addr_nums", fuzz.token_set_ratio), -1)
    first_num = pd.Series(nums).str.split(" ", n=1).str[0].to_numpy()
    df["o_num_first_eq"] = np.where(has & both_nums, first_num[ti] == first_num[to], -1).astype(np.float32)
    df["a2_empty"] = (trec["addr_clean"].str.len().to_numpy()[ti] == 0).astype(np.float32)
    df["nonlatin2"] = trec["name_nonlatin"].to_numpy()[ti].astype(np.float32)
    df["is_s3"] = trec["id"].str.startswith("S3-").to_numpy()[ti].astype(np.float32)
    return df


def part3_predictions(s1, t, gt, dec) -> pd.DataFrame:
    """Stage-1 predictions for a fresh held-out S1 set (part 3), cached."""
    if PART3_PREDS_PATH.exists():
        return pd.read_parquet(PART3_PREDS_PATH)
    lo = dec["train_frac"] + dec["valid_frac"]
    u = np.random.default_rng(config.SEED).random(len(s1))
    part3 = (u >= lo) & (u < lo + 0.1)
    if GHOST_PATH.exists():
        part3 &= ~np.load(GHOST_PATH)
    c = pd.read_parquet(config.WORK_DIR / "train_cands.parquet",
                        columns=["s1", "t", "bits", "cos_name", "cos_addr", "cos_comb"])
    c = add_context_features(c)
    c = c[part3[c["s1"].to_numpy()]].reset_index(drop=True)
    c["y"] = label_pairs(c, s1, t, gt)
    c = featurize(c, s1, t)
    model = lgb.Booster(model_file=str(MODEL_PATH))
    p = model.predict(c[FEATURES], num_iteration=dec.get("best_iter")).astype(np.float32)
    out = c[["s1", "t", "y"]].assign(p=p)
    out.to_parquet(PART3_PREDS_PATH, index=False)
    return out


def train_stage2():
    t0 = time.time()
    dec = json.loads(PARAMS_PATH.read_text())
    s1, t = load_records("train")
    gt = load_ground_truth_pairs()
    va = pd.read_parquet(VALID_PREDS_PATH)
    p3 = part3_predictions(s1, t, gt, dec)
    print(f"stage-1 preds: part1 {len(va):,} pairs, part3 {len(p3):,} pairs ({time.time() - t0:.0f}s)", flush=True)

    ces1 = {sfx: load_ce("part1", len(va), sfx) for sfx in CE_SUFFIXES}
    ces3 = {sfx: load_ce("part3", len(p3), sfx) for sfx in CE_SUFFIXES}
    ces1 = {k: v for k, v in ces1.items() if v is not None and ces3[k] is not None}
    ces3 = {k: ces3[k] for k in ces1}
    feats = S2_FEATURES + sum((ce_feature_names(k) for k in ces1), []) + (["ce_mean"] if len(ces1) > 1 else [])
    feats += SUPPORT_FEATURES if USE_SUPPORT else []
    X1 = stage2_features(va["s1"].to_numpy(), va["t"].to_numpy(), va["p"].to_numpy(), t, s1rec=s1, ces=ces1)
    X3 = stage2_features(p3["s1"].to_numpy(), p3["t"].to_numpy(), p3["p"].to_numpy(), t, s1rec=s1, ces=ces3)
    if USE_TSIDE:
        tab = tside_table("train")
        X1 = pd.concat([X1, tside_lookup(tab, va["s1"].to_numpy(), va["t"].to_numpy())], axis=1)
        X3 = pd.concat([X3, tside_lookup(tab, p3["s1"].to_numpy(), p3["t"].to_numpy())], axis=1)
        del tab
        feats += TSIDE_FEATURES
    if USE_TWIN:
        X1 = pd.concat([X1, twin_features(va["s1"].to_numpy(), va["t"].to_numpy(), va["p"].to_numpy(), t, s1)], axis=1)
        X3 = pd.concat([X3, twin_features(p3["s1"].to_numpy(), p3["t"].to_numpy(), p3["p"].to_numpy(), t, s1)], axis=1)
        feats += TWIN_FEATURES
    print(f"stage-2 features done, cross-encoders {list(ces1) or 'OFF'}, support {'ON' if USE_SUPPORT else 'OFF'}, "
          f"record-side {'ON' if USE_TSIDE else 'OFF'} ({time.time() - t0:.0f}s)", flush=True)

    # Early stopping on a 20% S1 slice of part 1; part 3 stays untouched for evaluation.
    es = (va["s1"].to_numpy() % 5) == 0
    w_d = dec.get("w_distractor", 1.0)
    dmask = distractor_mask(t, gt)
    w1 = pair_weights(va["t"].to_numpy(), va["y"].to_numpy(), dmask, w_d)
    w3 = pair_weights(p3["t"].to_numpy(), p3["y"].to_numpy(), dmask, w_d)
    params = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_data_in_leaf=200,
                  feature_fraction=0.9, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
                  num_threads=config.N_JOBS, verbose=-1, seed=config.SEED)
    dtr = lgb.Dataset(X1[~es][feats], va["y"][~es], weight=w1[~es])
    des = lgb.Dataset(X1[es][feats], va["y"][es], weight=w1[es], reference=dtr)
    model = lgb.train(params, dtr, num_boost_round=2000, valid_sets=[des],
                      callbacks=[lgb.early_stopping(100), lgb.log_evaluation(200)])
    model.save_model(str(S2_MODEL_PATH))
    q = model.predict(X3[feats], num_iteration=model.best_iteration).astype(np.float32)
    # Held-out part-3 predictions (stage 1 p and stage 2 q) for comparisons / ensembling.
    p3[["s1", "t", "y", "p"]].assign(q=q).to_parquet(PART3_S2_PATH, index=False)

    lo = dec["train_frac"] + dec["valid_frac"]
    u = np.random.default_rng(config.SEED).random(len(s1))
    eval_mask = (u >= lo) & (u < lo + 0.1)
    if GHOST_PATH.exists():
        eval_mask &= ~np.load(GHOST_PATH)
    n_true = true_link_counts(s1, gt)
    a, b, y = p3["s1"].to_numpy(), p3["t"].to_numpy(), p3["y"].to_numpy()
    print("\nSTAGE 1 on part 3 (baseline):", flush=True)
    d1 = tune(a, b, y, p3["p"].to_numpy(), n_true, eval_mask, w=w3)
    print("\nSTAGE 2 on part 3:", flush=True)
    d2 = tune(a, b, y, q, n_true, eval_mask, w=w3)
    d2["w_distractor"] = w_d
    d2["best_iter"] = model.best_iteration
    d2["features"] = feats
    d2["ce_suffixes"] = list(ces1)
    d2["stage1_part3_f05"] = d1["valid_f05"]
    S2_PARAMS_PATH.write_text(json.dumps(d2, indent=2))
    print(f"\nSTAGE-1 part3 F0.5 {d1['valid_f05']:.4f}  ->  STAGE-2 part3 F0.5 {d2['valid_f05']:.4f}", flush=True)
    imp = pd.Series(model.feature_importance("gain"), index=feats).sort_values(ascending=False)
    print("stage-2 top features:\n", (imp / imp.sum()).head(10).round(3).to_string())
    print(f"done in {time.time() - t0:.0f}s")


def dump_part3():
    """Held-out part-3 stage-2 predictions from the SAVED stage-2 model (no retraining)."""
    t0 = time.time()
    dec = json.loads(S2_PARAMS_PATH.read_text())
    feats = dec.get("features", S2_FEATURES)
    s1, t = load_records("train")
    p3 = pd.read_parquet(PART3_PREDS_PATH)
    ces = {sfx: load_ce("part3", len(p3), sfx) for sfx in dec.get("ce_suffixes", [""] if "ce" in feats else [])}
    X3 = stage2_features(p3["s1"].to_numpy(), p3["t"].to_numpy(), p3["p"].to_numpy(), t, s1rec=s1, ces=ces)
    if any(f in feats for f in TSIDE_FEATURES):
        X3 = pd.concat([X3, tside_lookup(tside_table("train"), p3["s1"].to_numpy(), p3["t"].to_numpy())], axis=1)
    model = lgb.Booster(model_file=str(S2_MODEL_PATH))
    q = model.predict(X3[feats], num_iteration=dec.get("best_iter")).astype(np.float32)
    p3[["s1", "t", "y", "p"]].assign(q=q).to_parquet(PART3_S2_PATH, index=False)
    print(f"{PART3_S2_PATH.name} written ({len(q):,} pairs, {time.time() - t0:.0f}s)")


def predict_stage2(ce_override=None, out_dir=None, override_sfx=""):
    """ce_override: extra score file(s) (e.g. ce_test_fr.npy, comma-separated for several); where they
    are not NaN they replace the cross-encoder score of the matching suffix in override_sfx
    (comma-separated, same order), so only that subset (one country) changes.
    out_dir: write the two TSVs there."""
    overrides = {}
    if ce_override:
        files = ce_override.split(",")
        sfxs = override_sfx.split(",") if override_sfx else [""] * len(files)
        assert len(files) == len(sfxs), "--ce-override and --override-sfx need the same number of entries"
        overrides = dict(zip(sfxs, files))
    t0 = time.time()
    s1, t = load_split("test", T_COLS)
    c = pd.read_parquet(config.WORK_DIR / "test_cands.parquet", columns=["s1", "t"])
    p = np.load(PROBS_PATH)
    assert len(p) == len(c), "test_probs.npy does not match test_cands.parquet"
    dec = json.loads(S2_PARAMS_PATH.read_text())
    a, b = c["s1"].to_numpy(), c["t"].to_numpy()
    feats = dec.get("features", S2_FEATURES)
    ces = {}
    for sfx in dec.get("ce_suffixes", [""] if "ce" in feats else []):
        ce = load_ce("test", len(c), sfx)
        assert ce is not None, f"stage-2 model uses cross-encoder '{sfx}': run score_ce.py --sets test first"
        if sfx in overrides:
            o = np.load(config.WORK_DIR / overrides[sfx])
            assert len(o) == len(ce), f"{overrides[sfx]} does not match test_cands.parquet"
            ce = np.where(np.isnan(o), ce, o).astype(np.float32)
            print(f"cross-encoder '{sfx}' replaced for {(~np.isnan(o)).sum():,} pairs from {overrides[sfx]}", flush=True)
        ces[sfx] = ce
    if any(f in feats for f in SUPPORT_FEATURES):
        assert USE_SUPPORT, "stage-2 model uses support features: run with ER_S2_SUPPORT=1"
    X = stage2_features(a, b, p, t, s1rec=s1, ces=ces)
    if any(f in feats for f in TSIDE_FEATURES):
        X = pd.concat([X, tside_lookup(tside_table("test"), a, b)], axis=1)
    if any(f in feats for f in TWIN_FEATURES):
        X = pd.concat([X, twin_features(a, b, p, t, s1)], axis=1)
    model = lgb.Booster(model_file=str(S2_MODEL_PATH))
    # Stage 2 runs only on the pairs stage 1 passes on (prune.select, the same set the cross-encoders
    # score); the list-context features above still use every candidate's stage-1 probability.
    sel = select(a, p)
    q = np.zeros(len(a), dtype=np.float32)
    q[sel] = model.predict(X.loc[sel, feats], num_iteration=dec.get("best_iter")).astype(np.float32)
    print(f"stage 2 scored {sel.sum():,} of {len(a):,} candidate pairs ({sel.sum() / len(s1):.1f} per S1)", flush=True)
    out_dir = config.OUT_DIR if out_dir is None else config.PROJECT_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    probs_name = f"test_probs_stage2{S2_TAG}.npy" if not overrides else os.environ.get("ER_OVERRIDE_PROBS", "test_probs_stage2_override.npy")
    np.save(config.WORK_DIR / probs_name, q)
    s1_ids, t_ids = s1["id"].to_numpy(), t["id"].to_numpy()
    write_id_lists(out_dir / "candidate_pairs.tsv", s1_ids, s1_ids[a[sel]], t_ids[b[sel]], "candidate_entity_ids")
    m = apply_rule(a, b, q, dec) & sel
    out = write_id_lists(out_dir / "matching_results.tsv", s1_ids, s1_ids[a[m]], t_ids[b[m]],
                         "matched_entity_ids")
    print(f"done in {time.time() - t0:.0f}s: {m.sum():,} links, "
          f"{(out['matched_entity_ids'] == '').mean():.1%} S1 predicted as singletons, rule {dec}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--predict", action="store_true")
    ap.add_argument("--prep", action="store_true")
    ap.add_argument("--dump-part3", action="store_true", help="part-3 predictions of the saved stage-2 model")
    ap.add_argument("--ce-override", default=None, help="with --predict: e.g. ce_test_fr.npy")
    ap.add_argument("--out-dir", default=None, help="with --predict: folder (relative to project root) for the TSVs")
    ap.add_argument("--override-sfx", default="", help="which cross-encoder the override replaces ('' or '_v2')")
    args = ap.parse_args()
    if args.dump_part3:
        dump_part3()
    elif args.predict:
        predict_stage2(args.ce_override, args.out_dir, args.override_sfx)
    elif args.prep:
        s1_, t_ = load_records("train")
        part3_predictions(s1_, t_, load_ground_truth_pairs(), json.loads(PARAMS_PATH.read_text()))
        print(f"part-3 stage-1 predictions ready: {PART3_PREDS_PATH}")
    else:
        train_stage2()
