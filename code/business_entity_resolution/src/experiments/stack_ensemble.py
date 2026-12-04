"""Learned combination (stacking) of pipeline A and pipeline B instead of a weighted average.

Trained on the S1 entities held out in BOTH pipelines (our part 3 ∩ their validation fold), with
5-fold cross-validation by S1 so the reported score is out-of-fold. Features per candidate pair
(union of both candidate sets):
  pA (stage 2), pA1 (stage 1), ceA / ceA2 (our two cross-encoders), pB (their final)
  availability flags, their average / difference, and per-S1 context of each score
  (rank, max, second max, sum), which lets the model learn WHEN to trust which pipeline.
The decision rule is tuned on the out-of-fold stacked probability exactly like compare_ensemble.py.

Usage: python stack_ensemble.py B_VAL.tsv.gz                    # CV score vs averaging, train final model
       python stack_ensemble.py B_VAL.tsv.gz --predict B_TEST.tsv.gz --ours-probs test_probs_stage2_r2.npy \
              --ce-files ce_test.npy,ce_test_v2.npy [--ce-override ce_test_fr1_r2.npy,ce_test_v2_fr_r2.npy] \
              --out-dir output_stack
"""
import argparse
import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

import config
from blocking import load_split
from decide import apply_rule, f05_from_masks, tune, write_id_lists
from evaluate import load_ground_truth_pairs
from train import PARAMS_PATH, distractor_mask

W_DISTRACTOR = 1.9
STACK_MODEL = config.WORK_DIR / "stack_model.txt"
STACK_DEC = config.WORK_DIR / "stack_decision.json"
BASE = ["pA", "pA1", "ceA", "ceA2", "pB", "hasA", "hasB", "avg", "diff"]


def context(df: pd.DataFrame) -> pd.DataFrame:
    """Per-S1 rank / max / second / sum of each score (NaN-safe)."""
    for col in ("pA", "pB", "avg", "ceA2"):
        v = df[col].fillna(-1.0)
        g = v.groupby(df["s1k"])
        df[col + "_rank"] = g.rank(ascending=False, method="first").astype(np.float32)
        df[col + "_max"] = g.transform("max").astype(np.float32)
        df[col + "_gap"] = (df[col + "_max"] - v).astype(np.float32)
        df[col + "_sum"] = df[col].fillna(0).groupby(df["s1k"]).transform("sum").astype(np.float32)
    # second-highest average per S1 (vectorized: sort by S1 then score)
    v = df["avg"].fillna(-1.0).to_numpy()
    g = df["s1k"].to_numpy()
    order = np.lexsort((-v, g))
    gs = g[order]
    start = np.r_[0, np.flatnonzero(gs[1:] != gs[:-1]) + 1]
    sizes = np.diff(np.r_[start, len(gs)])
    second = np.where(sizes > 1, v[order][np.minimum(start + 1, len(gs) - 1)], -1.0)
    out = np.empty(len(v), dtype=np.float32)
    out[order] = np.repeat(second, sizes)
    df["avg_second"] = out
    return df


FEATURES = BASE + [f"{c}_{k}" for c in ("pA", "pB", "avg", "ceA2") for k in ("rank", "max", "gap", "sum")] + ["avg_second"]


def build(ours: pd.DataFrame, theirs: pd.DataFrame) -> pd.DataFrame:
    """ours: s1_id, t_id, pA, pA1, ceA, ceA2 ; theirs: s1_id, t_id, pB -> union with features."""
    m = ours.merge(theirs, on=["s1_id", "t_id"], how="outer")
    m["hasA"] = m["pA"].notna().astype(np.float32)
    m["hasB"] = m["pB"].notna().astype(np.float32)
    m["avg"] = m[["pA", "pB"]].mean(axis=1)
    m["diff"] = m["pA"] - m["pB"]
    m["s1k"] = pd.factorize(m["s1_id"])[0]
    return context(m)


def lgb_params():
    return dict(objective="binary", learning_rate=0.05, num_leaves=31, min_data_in_leaf=100, feature_fraction=0.9,
                bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, num_threads=config.N_JOBS, verbose=-1,
                seed=config.SEED)


def train_and_eval(b_val: str):
    t0 = time.time()
    dec = json.loads(PARAMS_PATH.read_text())
    s1, t = load_split("train", ["id"])
    gt = load_ground_truth_pairs()
    lo = dec["train_frac"] + dec["valid_frac"]
    u = np.random.default_rng(config.SEED).random(len(s1))
    our_eval = pd.Index(s1["id"][(u >= lo) & (u < lo + 0.1)])
    th = pd.read_csv(b_val, sep="\t")
    common = our_eval.intersection(pd.Index(th["s1_id"].unique()))

    p3 = pd.read_parquet(config.WORK_DIR / "part3_stage2.parquet")
    ce1 = np.load(config.WORK_DIR / "ce_part3.npy")
    ce2 = np.load(config.WORK_DIR / "ce_part3_v2.npy")
    ours = pd.DataFrame({"s1_id": s1["id"].to_numpy()[p3["s1"].to_numpy()], "t_id": t["id"].to_numpy()[p3["t"].to_numpy()],
                         "pA": p3["q"].to_numpy(), "pA1": p3["p"].to_numpy(), "ceA": ce1, "ceA2": ce2})
    ours = ours[ours["s1_id"].isin(common)]
    theirs = th[th["s1_id"].isin(common)].rename(columns={"p_final": "pB"})[["s1_id", "t_id", "pB"]]
    m = build(ours, theirs)

    key = set(zip(gt["s1_id"], gt["t_id"]))
    y = np.fromiter(((a, b) in key for a, b in zip(m["s1_id"], m["t_id"])), dtype=np.int8, count=len(m))
    is_dist = m["t_id"].isin(set(t["id"][distractor_mask(t, gt)])).to_numpy()
    w = np.where((y == 0) & is_dist, W_DISTRACTOR, 1.0)
    ids = pd.Index(common)
    s1_idx = ids.get_indexer(m["s1_id"])
    t_codes = pd.factorize(m["t_id"])[0]
    n_true = gt.groupby("s1_id").size().reindex(ids, fill_value=0).to_numpy()
    ev = np.ones(len(ids), dtype=bool)
    print(f"common S1 {len(ids):,}, union pairs {len(m):,}, positives {y.sum():,} ({time.time() - t0:.0f}s)", flush=True)

    # baseline: the tuned weighted average (same union, same rule search)
    wa = json.loads((config.WORK_DIR / "ensemble_decision.json").read_text())["w_ours"]
    base_p = np.where(m["pA"].isna(), m["pB"], np.where(m["pB"].isna(), m["pA"], wa * m["pA"] + (1 - wa) * m["pB"]))
    d_base = tune(s1_idx, t_codes, y, base_p.astype(np.float32), n_true, ev, log=lambda *_: None, w=w)
    print(f"weighted average (w_ours={wa}): weighted F0.5 {d_base['valid_f05']:.5f}", flush=True)

    fold = s1_idx % 5
    oof = np.zeros(len(m), dtype=np.float32)
    iters = []
    for k in range(5):
        tr, va = fold != k, fold == k
        wt = np.where((y == 0) & is_dist, W_DISTRACTOR, 1.0)
        mdl = lgb.train(lgb_params(), lgb.Dataset(m.loc[tr, FEATURES], y[tr], weight=wt[tr]), num_boost_round=2000,
                        valid_sets=[lgb.Dataset(m.loc[va, FEATURES], y[va], weight=wt[va])],
                        callbacks=[lgb.early_stopping(100, verbose=False)])
        oof[va] = mdl.predict(m.loc[va, FEATURES], num_iteration=mdl.best_iteration)
        iters.append(mdl.best_iteration)
    d_stack = tune(s1_idx, t_codes, y, oof, n_true, ev, log=lambda *_: None, w=w)
    print(f"stacked (5-fold OOF): weighted F0.5 {d_stack['valid_f05']:.5f}  (gain {d_stack['valid_f05'] - d_base['valid_f05']:+.5f})",
          flush=True)
    final = lgb.train(lgb_params(), lgb.Dataset(m[FEATURES], y, weight=w), num_boost_round=int(np.mean(iters) * 1.1))
    final.save_model(str(STACK_MODEL))
    d_stack["n_iter"] = final.num_trees()
    d_stack["baseline_f05"] = d_base["valid_f05"]
    STACK_DEC.write_text(json.dumps(d_stack, indent=2))
    imp = pd.Series(final.feature_importance("gain"), index=FEATURES).sort_values(ascending=False)
    print("top stack features:\n", (imp / imp.sum()).head(8).round(3).to_string())
    print(f"saved {STACK_MODEL} and {STACK_DEC} ({time.time() - t0:.0f}s)")


def predict(b_test: str, ours_probs: str, ce_files: str, ce_override: str, out_dir: str):
    t0 = time.time()
    s1, t = load_split("test", ["id"])
    c = pd.read_parquet(config.WORK_DIR / "test_cands.parquet", columns=["s1", "t"])
    cols = {"pA": np.load(config.WORK_DIR / ours_probs), "pA1": np.load(config.WORK_DIR / "test_probs.npy")}
    ce_names = ce_files.split(",")
    overrides = ce_override.split(",") if ce_override else [None] * len(ce_names)
    for name, f, o in zip(("ceA", "ceA2"), ce_names, overrides):
        v = np.load(config.WORK_DIR / f)
        if o:
            ov = np.load(config.WORK_DIR / o)
            v = np.where(np.isnan(ov), v, ov)
        cols[name] = v
    ours = pd.DataFrame({"s1_id": s1["id"].to_numpy()[c["s1"].to_numpy()], "t_id": t["id"].to_numpy()[c["t"].to_numpy()],
                         **cols})
    th = pd.read_csv(b_test, sep="\t")
    th.columns = ["s1_id", "t_id", "pB"]
    m = build(ours, th)
    print(f"test union pairs {len(m):,} ({time.time() - t0:.0f}s)", flush=True)
    mdl = lgb.Booster(model_file=str(STACK_MODEL))
    q = mdl.predict(m[FEATURES]).astype(np.float32)
    dec = json.loads(STACK_DEC.read_text())
    s1_idx = pd.Index(s1["id"]).get_indexer(m["s1_id"])
    t_idx = pd.Index(t["id"]).get_indexer(m["t_id"])
    keep = apply_rule(s1_idx, t_idx, q, dec)
    out = config.PROJECT_ROOT / out_dir
    out.mkdir(parents=True, exist_ok=True)
    s1_ids = s1["id"].to_numpy()
    write_id_lists(out / "candidate_pairs.tsv", s1_ids, m["s1_id"].to_numpy(), m["t_id"].to_numpy(), "candidate_entity_ids")
    res = write_id_lists(out / "matching_results.tsv", s1_ids, m["s1_id"].to_numpy()[keep], m["t_id"].to_numpy()[keep],
                         "matched_entity_ids")
    print(f"done in {time.time() - t0:.0f}s: {keep.sum():,} links, {(res['matched_entity_ids'] == '').mean():.1%} empty -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("b_val")
    ap.add_argument("--predict", default=None, help="pipeline B test export -> write submission files")
    ap.add_argument("--ours-probs", default="test_probs_stage2.npy")
    ap.add_argument("--ce-files", default="ce_test.npy,ce_test_v2.npy")
    ap.add_argument("--ce-override", default=None)
    ap.add_argument("--out-dir", default="output_stack")
    a = ap.parse_args()
    if a.predict:
        predict(a.predict, a.ours_probs, a.ce_files, a.ce_override, a.out_dir)
    else:
        train_and_eval(a.b_val)
