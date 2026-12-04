"""Step 4: train the LightGBM pair classifier on train candidates and tune the decision rule.

Split is by Source-1 entity (never by pair), so all candidates of one S1 are either in the
training part or in the validation part — otherwise the validation score would be inflated.

Distractor weighting: in train 26% of S2/S3 records match no S1, in test ~40% (5.8 vs 4.7 records
per S1, and the share of records with an exact "family" sibling drops exactly as extra loner
look-alikes would make it). Wrong pairs whose S2/S3 record is such a distractor therefore get
weight W = (0.40/0.60)/(0.26/0.74) ~ 1.9 in training, and a wrong link to a distractor counts W times
when the decision rule is tuned, so validation mimics the test set.

Usage: python train.py [--train-frac 0.3] [--valid-frac 0.1] [--rounds 3000] [--w-distractor 1.9]
"""
import argparse
import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

import config
from blocking import GHOST_PATH, load_split
from decide import tune
from evaluate import load_ground_truth_pairs
from features import FEATURES, REC_COLS, add_context_features, add_string_features, build_token_stats, load_records

MODEL_PATH = config.WORK_DIR / "lgb_model.txt"
PARAMS_PATH = config.WORK_DIR / "decision.json"
VALID_PREDS_PATH = config.WORK_DIR / "valid_preds.parquet"


def split_parts(n_s1: int, train_frac: float, valid_frac: float) -> np.ndarray:
    """0 = train, 1 = validation, 2 = unused, per S1 row (deterministic).

    Ghost S1 rows (hidden during blocking, see blocking.GHOST_PATH) are never used: they have no
    candidates, and their S2/S3 records serve as unmatched distractors for everyone else.
    """
    u = np.random.default_rng(config.SEED).random(n_s1)
    part = np.where(u < train_frac, 0, np.where(u < train_frac + valid_frac, 1, 2))
    if GHOST_PATH.exists():
        part[np.load(GHOST_PATH)] = 2
    return part


def label_pairs(c: pd.DataFrame, s1: pd.DataFrame, t: pd.DataFrame, gt: pd.DataFrame) -> np.ndarray:
    """1 if (s1, t) is a ground-truth link, else 0."""
    gi = pd.Index(s1["id"]).get_indexer(gt["s1_id"]).astype(np.int64)
    gj = pd.Index(t["id"]).get_indexer(gt["t_id"]).astype(np.int64)
    true_keys = np.sort(gi * len(t) + gj)
    keys = c["s1"].to_numpy(np.int64) * len(t) + c["t"].to_numpy(np.int64)
    pos = np.searchsorted(true_keys, keys)
    pos[pos == len(true_keys)] = 0
    return (true_keys[pos] == keys).astype(np.int8)


def distractor_mask(t: pd.DataFrame, gt: pd.DataFrame) -> np.ndarray:
    """True for S2/S3 records that match no S1 at all in the ground truth."""
    return ~t["id"].isin(gt["t_id"]).to_numpy()


def pair_weights(t_idx: np.ndarray, y: np.ndarray, dmask: np.ndarray, w_distractor: float) -> np.ndarray:
    """w_distractor for wrong pairs whose S2/S3 record is a distractor, 1 otherwise."""
    return np.where((y == 0) & dmask[t_idx], w_distractor, 1.0).astype(np.float32)


def true_link_counts(s1: pd.DataFrame, gt: pd.DataFrame) -> np.ndarray:
    """Number of ground-truth links per S1 row (0 for singletons)."""
    gi = pd.Index(s1["id"]).get_indexer(gt["s1_id"])
    return np.bincount(gi[gi >= 0], minlength=len(s1))


def featurize(c: pd.DataFrame, s1, t, chunk: int = 3_000_000) -> pd.DataFrame:
    """String features in chunks (keeps peak memory bounded)."""
    parts = [add_string_features(c.iloc[i:i + chunk].copy(), s1, t) for i in range(0, len(c), chunk)]
    return pd.concat(parts, ignore_index=True)


def tune_and_save(va: pd.DataFrame, p: np.ndarray, s1: pd.DataFrame, t: pd.DataFrame, gt: pd.DataFrame,
                  part: np.ndarray, extra: dict, w_distractor: float) -> dict:
    """Cache validation predictions, grid-search the decision rule (distractor-weighted), write decision.json."""
    va[["s1", "t", "y"]].assign(p=p).to_parquet(VALID_PREDS_PATH, index=False)
    w = pair_weights(va["t"].to_numpy(), va["y"].to_numpy(), distractor_mask(t, gt), w_distractor)
    dec = tune(va["s1"].to_numpy(), va["t"].to_numpy(), va["y"].to_numpy(), p,
               true_link_counts(s1, gt), part == 1, w=w)
    dec.update(extra)
    dec["w_distractor"] = w_distractor
    PARAMS_PATH.write_text(json.dumps(dec, indent=2))
    print(f"BEST valid macro F0.5 = {dec['valid_f05']:.4f} with {dec}", flush=True)
    return dec


def main(train_frac: float, valid_frac: float, rounds: int, w_distractor: float):
    t0 = time.time()
    s1, t = load_records("train")
    c = pd.read_parquet(config.WORK_DIR / "train_cands.parquet",
                        columns=["s1", "t", "bits", "cos_name", "cos_addr", "cos_comb"])
    c = add_context_features(c)
    print(f"candidates {len(c):,}, context features done ({time.time() - t0:.0f}s)", flush=True)

    gt = load_ground_truth_pairs()
    if config.V8_FEATURES:
        # Word-swap statistics from S1 rows used nowhere else (not train / valid / stage-2 part 3).
        u = np.random.default_rng(config.SEED).random(len(s1))
        stat_rows = u >= train_frac + valid_frac + 0.1
        if GHOST_PATH.exists():
            stat_rows &= ~np.load(GHOST_PATH)
        cs = c[stat_rows[c["s1"].to_numpy()] & (c["rank_comb"].to_numpy() < 10)]
        build_token_stats(cs["s1"].to_numpy(), cs["t"].to_numpy(), label_pairs(cs, s1, t, gt), s1, t)
        del cs

    part = split_parts(len(s1), train_frac, valid_frac)
    pair_part = part[c["s1"].to_numpy()]
    c = c[pair_part < 2].reset_index(drop=True)
    pair_part = pair_part[pair_part < 2]

    c["y"] = label_pairs(c, s1, t, gt)
    c = featurize(c, s1, t)
    print(f"features for {len(c):,} pairs ({time.time() - t0:.0f}s), positive rate {c['y'].mean():.3f}", flush=True)

    tr, va = c[pair_part == 0], c[pair_part == 1].reset_index(drop=True)
    dmask = distractor_mask(t, gt)
    w_tr = pair_weights(tr["t"].to_numpy(), tr["y"].to_numpy(), dmask, w_distractor)
    w_va = pair_weights(va["t"].to_numpy(), va["y"].to_numpy(), dmask, w_distractor)
    params = dict(objective="binary", learning_rate=0.1, num_leaves=255, min_data_in_leaf=200,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
                  num_threads=config.N_JOBS, verbose=-1, seed=config.SEED)
    dtr = lgb.Dataset(tr[FEATURES], tr["y"], weight=w_tr, free_raw_data=True)
    dva = lgb.Dataset(va[FEATURES], va["y"], weight=w_va, reference=dtr)
    model = lgb.train(params, dtr, num_boost_round=rounds, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(100), lgb.log_evaluation(100)])
    model.save_model(str(MODEL_PATH))
    print(f"model trained ({time.time() - t0:.0f}s), best iter {model.best_iteration}", flush=True)

    p = model.predict(va[FEATURES], num_iteration=model.best_iteration).astype(np.float32)
    tune_and_save(va, p, s1, t, gt, part, {"best_iter": model.best_iteration, "train_frac": train_frac,
                                            "valid_frac": valid_frac}, w_distractor)
    imp = pd.Series(model.feature_importance("gain"), index=FEATURES).sort_values(ascending=False)
    print("top features:\n", (imp / imp.sum()).head(15).round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-frac", type=float, default=0.3)
    ap.add_argument("--valid-frac", type=float, default=0.1)
    ap.add_argument("--rounds", type=int, default=3000)
    ap.add_argument("--w-distractor", type=float, default=1.9)
    a = ap.parse_args()
    main(a.train_frac, a.valid_frac, a.rounds, a.w_distractor)
