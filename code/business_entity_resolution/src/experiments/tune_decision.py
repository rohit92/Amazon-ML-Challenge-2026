"""Step 4b: re-tune the decision rule for an already trained model (no retraining).

Rebuilds the validation split train.py used (same seed and fractions), scores those S1
entities' candidates with the saved model once (cached in valid_preds.parquet), then
grid-searches exclusive / thr / t_min / alpha and rewrites decision.json.

Usage: python tune_decision.py [--train-frac 0.2] [--valid-frac 0.1]
       (pass the fractions the saved model was trained with)
"""
import argparse
import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

import config
from blocking import load_split
from evaluate import load_ground_truth_pairs
from features import FEATURES, REC_COLS, load_records, add_context_features
from train import (MODEL_PATH, PARAMS_PATH, VALID_PREDS_PATH, featurize, label_pairs, split_parts,
                   tune_and_save)


def main(train_frac: float, valid_frac: float):
    t0 = time.time()
    s1, t = load_records("train")
    gt = load_ground_truth_pairs()
    part = split_parts(len(s1), train_frac, valid_frac)
    old = json.loads(PARAMS_PATH.read_text())

    if VALID_PREDS_PATH.exists():
        va = pd.read_parquet(VALID_PREDS_PATH)
        p = va["p"].to_numpy()
    else:
        c = pd.read_parquet(config.WORK_DIR / "train_cands.parquet",
                            columns=["s1", "t", "bits", "cos_name", "cos_addr", "cos_comb"])
        c = add_context_features(c)
        c = c[part[c["s1"].to_numpy()] == 1].reset_index(drop=True)
        c["y"] = label_pairs(c, s1, t, gt)
        va = featurize(c, s1, t)
        model = lgb.Booster(model_file=str(MODEL_PATH))
        p = model.predict(va[FEATURES], num_iteration=old.get("best_iter")).astype(np.float32)
    print(f"validation predictions for {len(va):,} pairs ({time.time() - t0:.0f}s)", flush=True)

    keep = {k: old[k] for k in ("best_iter",) if k in old}
    keep.update({"train_frac": train_frac, "valid_frac": valid_frac})
    tune_and_save(va, p, s1, t, gt, part, keep, old.get("w_distractor", 1.0))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-frac", type=float, default=0.2)
    ap.add_argument("--valid-frac", type=float, default=0.1)
    a = ap.parse_args()
    main(a.train_frac, a.valid_frac)
