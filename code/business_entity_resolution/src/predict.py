"""Step 6: score all test candidates and write the two submission files.

Outputs (TAB-separated, one row per test Source-1 entity):
    <OUT_DIR>/candidate_pairs.tsv   every candidate the model scored (the blocking output)
    <OUT_DIR>/matching_results.tsv  final matches after the tuned decision rule (see decide.py)

Usage: python predict.py                # score candidates with the saved model, then decide
       python predict.py --reuse-probs  # only re-apply decision.json to the saved test probabilities
"""
import argparse
import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

import config
from blocking import load_split
from decide import apply_rule, write_id_lists
from features import FEATURES, REC_COLS, load_records, add_context_features, add_string_features
from train import MODEL_PATH, PARAMS_PATH

PROBS_PATH = config.WORK_DIR / "test_probs.npy"


def score(c: pd.DataFrame, s1, t, best_iter, chunk: int = 3_000_000) -> np.ndarray:
    """Model probability for every candidate pair (features built chunk by chunk)."""
    t0 = time.time()
    c = add_context_features(c)
    model = lgb.Booster(model_file=str(MODEL_PATH))
    p = np.empty(len(c), dtype=np.float32)
    for i in range(0, len(c), chunk):
        f = add_string_features(c.iloc[i:i + chunk].copy(), s1, t)
        p[i:i + chunk] = model.predict(f[FEATURES], num_iteration=best_iter)
        print(f"  scored {min(i + chunk, len(c)):,}/{len(c):,} ({time.time() - t0:.0f}s)", flush=True)
    np.save(PROBS_PATH, p)
    return p


def main(reuse_probs: bool):
    t0 = time.time()
    s1, t = load_records("test")
    c = pd.read_parquet(config.WORK_DIR / "test_cands.parquet",
                        columns=["s1", "t", "bits", "cos_name", "cos_addr", "cos_comb"])
    dec = json.loads(PARAMS_PATH.read_text())
    print(f"{len(c):,} candidate pairs, decision rule {dec}", flush=True)
    if reuse_probs:
        p = np.load(PROBS_PATH)
        assert len(p) == len(c), "test_probs.npy does not match test_cands.parquet — rerun without --reuse-probs"
    else:
        p = score(c, s1, t, dec.get("best_iter"))

    s1_arr, t_arr = c["s1"].to_numpy(), c["t"].to_numpy()
    s1_ids, t_ids = s1["id"].to_numpy(), t["id"].to_numpy()
    write_id_lists(config.OUT_DIR / "candidate_pairs.tsv", s1_ids, s1_ids[s1_arr], t_ids[t_arr],
                   "candidate_entity_ids")
    m = apply_rule(s1_arr, t_arr, p, dec)
    out = write_id_lists(config.OUT_DIR / "matching_results.tsv", s1_ids, s1_ids[s1_arr[m]], t_ids[t_arr[m]],
                         "matched_entity_ids")
    empty = (out["matched_entity_ids"] == "").mean()
    print(f"done in {time.time() - t0:.0f}s: {m.sum():,} links, {empty:.1%} S1 predicted as singletons")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse-probs", action="store_true")
    main(ap.parse_args().reuse_probs)
