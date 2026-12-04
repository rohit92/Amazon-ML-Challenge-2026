"""Re-score the pairs the A+B ensemble is unsure about with the fine-tuned LLM(s) (train_llm.py).

Only pairs with LO < p_ens < HI are sent to the LLM. For them
    p = (1 - lam) * p_ens + lam * p_llm            (p_llm = mean over --models)
and every other pair keeps p_ens. lam and the decision rule are tuned on the S1 entities held out
in both pipelines (same set as compare_ensemble.py). lam is chosen by 2-fold cross-validation over
those S1 (rule tuned on one half, scored on the other), so the reported gain is honest; lam = 0
(no change) is always a candidate, so the LLM is only used if it improves held-out F0.5.
LLM scores are cached in WORK_DIR (llm_scores_<val|test>_<model>.npz) and reused while the model
folder is unchanged.

Usage: python llm_rerank.py val  B_VAL.tsv.gz  [--models llm_model[,llm_model_4b]] [--lo 0.02 --hi 0.98]
       python llm_rerank.py test B_TEST.tsv.gz --ours-probs FILE --out-dir output_llm [--skip-country France]
"""
import argparse
import json
import os
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import pandas as pd
import torch

import config
from blocking import load_split
from decide import apply_rule, f05_from_masks, tune, write_id_lists
from evaluate import load_ground_truth_pairs
from train import PARAMS_PATH, distractor_mask
from train_ce import record_text
from train_llm import MAX_LEN, load_for_inference, prompt

W_DISTRACTOR = 1.9
LAMS = (0.0, 0.25, 0.5, 0.75, 1.0)
LLM_DEC = config.WORK_DIR / "llm_decision.json"


def quiet(*_):
    pass


@torch.no_grad()
def llm_scores(a, b, model_dir, batch):
    tok, model = load_for_inference(config.WORK_DIR / model_dir)
    texts = [prompt(x, z) for x, z in zip(a, b)]
    order = np.argsort([len(x) for x in texts])
    out = np.empty(len(texts), dtype=np.float32)
    t0 = time.time()
    for k, s in enumerate(range(0, len(order), batch)):
        idx = order[s:s + batch]
        enc = tok([texts[i] for i in idx], truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt").to("cuda")
        with torch.autocast("cuda", dtype=torch.float16):
            logit = model(**enc).logits.squeeze(-1)
        out[idx] = torch.sigmoid(logit.float()).cpu().numpy()
        if k % 200 == 0:
            done, el = s + len(idx), time.time() - t0
            print(f"    {model_dir}: {done:,}/{len(texts):,} ({el:.0f}s, ETA {(len(texts) - done) * el / max(done, 1) / 60:.0f} min)",
                  flush=True)
    bad = ~np.isfinite(out)
    if bad.any():
        print(f"    WARNING: {bad.sum():,} non-finite LLM scores -> those pairs keep the ensemble probability", flush=True)
        out[bad] = np.nan
    del model
    torch.cuda.empty_cache()
    return out


def model_stamp(model_dir) -> float:
    path = config.WORK_DIR / model_dir
    return max(f.stat().st_mtime for f in path.iterdir())


def cached_scores(tag, model_dir, keys, texts, batch):
    """LLM probabilities for the pairs `keys` (texts() -> a, b), cached per (set, model folder)."""
    f = config.WORK_DIR / f"llm_scores_{tag}_{model_dir}.npz"
    stamp = model_stamp(model_dir)
    if f.exists():
        z = np.load(f)
        if float(z["stamp"]) == stamp and len(z["keys"]) == len(keys) and (z["keys"] == keys).all():
            print(f"  reusing {f.name}", flush=True)
            return z["p"]
    a, b = texts()
    p = llm_scores(a, b, model_dir, batch)
    np.savez(f, keys=keys, p=p, stamp=stamp)
    return p


def mean_llm(tag, models, keys, texts, batch):
    return np.nanmean(np.vstack([cached_scores(tag, m, keys, texts, batch) for m in models]), axis=0)


def blend(p, unc, pl, lam):
    """p_ens outside the uncertain band / where the LLM score is missing, else the lam-mix."""
    out = p.copy()
    q = p[unc]
    out[unc] = np.where(np.isnan(pl), q, (1 - lam) * q + lam * pl)
    return out


def union(ours: pd.Series, theirs: pd.Series, w: float):
    """ours / theirs: probability Series indexed by int64 pair key -> (keys, p_ens)."""
    m = pd.concat({"o": ours, "t": theirs}, axis=1)
    o, t = m["o"].to_numpy(), m["t"].to_numpy()
    p = np.where(np.isnan(o), t, np.where(np.isnan(t), o, w * o + (1 - w) * t)).astype(np.float32)
    return m.index.to_numpy(np.int64), p


def texts_for(s1rec, trec, si, ti):
    a = [record_text(n, d) for n, d in zip(s1rec["name"].to_numpy()[si], s1rec["addr"].to_numpy()[si])]
    b = [record_text(n, d) for n, d in zip(trec["name"].to_numpy()[ti], trec["addr"].to_numpy()[ti])]
    return a, b


def logloss(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def run_val(b_val, models, lo, hi, batch):
    t0 = time.time()
    dec = json.loads(PARAMS_PATH.read_text())
    ens = json.loads((config.WORK_DIR / "ensemble_decision.json").read_text())
    s1, t = load_split("train", ["id", "name", "addr"])
    gt = load_ground_truth_pairs()
    nt = np.int64(len(t))
    lo_u = dec["train_frac"] + dec["valid_frac"]
    u = np.random.default_rng(config.SEED).random(len(s1))
    th = pd.read_csv(b_val, sep="\t")
    common = pd.Index(s1["id"][(u >= lo_u) & (u < lo_u + 0.1)]).intersection(pd.Index(th["s1_id"].unique()))
    p3 = pd.read_parquet(config.WORK_DIR / "part3_stage2.parquet")
    p3 = p3[pd.Index(s1["id"]).take(p3["s1"].to_numpy()).isin(common)]
    ours = pd.Series(p3["q"].to_numpy(), index=p3["s1"].to_numpy(np.int64) * nt + p3["t"].to_numpy(np.int64))
    th = th[th["s1_id"].isin(common)]
    ka = pd.Index(s1["id"]).get_indexer(th["s1_id"]).astype(np.int64)
    kb = pd.Index(t["id"]).get_indexer(th["t_id"]).astype(np.int64)
    theirs = pd.Series(th["p_final"].to_numpy(), index=ka * nt + kb).groupby(level=0).max()
    keys, p = union(ours.groupby(level=0).max(), theirs, ens["w_ours"])
    si, ti = keys // nt, keys % nt
    gi = pd.Index(s1["id"]).get_indexer(gt["s1_id"]).astype(np.int64)
    gj = pd.Index(t["id"]).get_indexer(gt["t_id"]).astype(np.int64)
    y = np.isin(keys, gi * nt + gj).astype(np.int8)
    w = np.where((y == 0) & distractor_mask(t, gt)[ti], W_DISTRACTOR, 1.0)
    ids = pd.Index(common)
    s1_idx = ids.get_indexer(s1["id"].to_numpy()[si])
    n_true = gt.groupby("s1_id").size().reindex(ids, fill_value=0).to_numpy()
    ev = np.ones(len(ids), dtype=bool)
    unc = (p > lo) & (p < hi)
    print(f"common S1 {len(ids):,}, union pairs {len(p):,}, uncertain {unc.sum():,} "
          f"(positives among them {y[unc].mean():.1%}) ({time.time() - t0:.0f}s)", flush=True)
    pl = mean_llm("val", models, keys[unc], lambda: texts_for(s1, t, si[unc], ti[unc]), batch)
    ok = ~np.isnan(pl)
    print(f"  uncertain pairs: logloss ensemble {logloss(y[unc][ok], p[unc][ok]):.4f} | "
          f"LLM {logloss(y[unc][ok], pl[ok]):.4f} | 50/50 {logloss(y[unc][ok], 0.5 * p[unc][ok] + 0.5 * pl[ok]):.4f}",
          flush=True)

    half = np.random.default_rng(config.SEED + 1).random(len(ids)) < 0.5   # 2 folds of common S1
    res = {}
    for lam in LAMS:
        pm = blend(p, unc, pl, lam)
        full = tune(s1_idx, ti, y, pm, n_true, ev, log=quiet, w=w)
        cv = 0.0
        for fold in (half, ~half):
            d = tune(s1_idx, ti, y, pm, n_true, ~fold, log=quiet, w=w)
            cv += f05_from_masks(s1_idx, y, apply_rule(s1_idx, ti, pm, d), n_true, fold, w) * fold.sum()
        full["cv_f05"] = cv / len(ids)
        print(f"  lam={lam}: 2-fold CV F0.5 {full['cv_f05']:.5f} | tuned-on-all F0.5 {full['valid_f05']:.5f} | "
              f"rule {full} ({time.time() - t0:.0f}s)", flush=True)
        res[lam] = full
    best = max(res, key=lambda k: res[k]["cv_f05"])
    if res[best]["cv_f05"] <= res[0.0]["cv_f05"]:
        best = 0.0
    out = dict(res[best], lam=best, lo=lo, hi=hi, models=models, w_ours=ens["w_ours"],
               base_cv_f05=res[0.0]["cv_f05"], base_f05=res[0.0]["valid_f05"])
    LLM_DEC.write_text(json.dumps(out, indent=2))
    print(f"BEST lam={best}: CV F0.5 {res[best]['cv_f05']:.5f} vs no LLM {res[0.0]['cv_f05']:.5f} "
          f"(honest gain {res[best]['cv_f05'] - res[0.0]['cv_f05']:+.5f}) -> {LLM_DEC}")


def run_test(b_test, ours_probs, out_dir, skip_country, batch):
    t0 = time.time()
    dec = json.loads(LLM_DEC.read_text())
    ens_dec = json.loads((config.WORK_DIR / "ensemble_decision.json").read_text())
    s1, t = load_split("test", ["id", "name", "addr", "country"])
    nt = np.int64(len(t))
    c = pd.read_parquet(config.WORK_DIR / "test_cands.parquet", columns=["s1", "t"])
    po = np.load(config.WORK_DIR / ours_probs)
    assert len(po) == len(c), f"{ours_probs} does not match test_cands.parquet"
    ours = pd.Series(po, index=c["s1"].to_numpy(np.int64) * nt + c["t"].to_numpy(np.int64)).groupby(level=0).max()
    th = pd.read_csv(b_test, sep="\t")
    ka = pd.Index(s1["id"]).get_indexer(th.iloc[:, 0]).astype(np.int64)
    kb = pd.Index(t["id"]).get_indexer(th.iloc[:, 1]).astype(np.int64)
    good = (ka >= 0) & (kb >= 0)
    theirs = pd.Series(th.iloc[:, 2].to_numpy()[good], index=ka[good] * nt + kb[good]).groupby(level=0).max()
    keys, p_ens = union(ours, theirs, dec["w_ours"])
    si, ti = keys // nt, keys % nt
    unc = (p_ens > dec["lo"]) & (p_ens < dec["hi"])
    print(f"test union {len(p_ens):,}, uncertain {unc.sum():,}, lam {dec['lam']}, models {dec['models']} "
          f"({time.time() - t0:.0f}s)", flush=True)
    p = p_ens
    if dec["lam"] > 0:
        pl = mean_llm("test", dec["models"], keys[unc], lambda: texts_for(s1, t, si[unc], ti[unc]), batch)
        if skip_country:
            pl[s1["country"].astype(str).to_numpy()[si[unc]] == skip_country] = np.nan
            print(f"  {skip_country} pairs keep the ensemble probability", flush=True)
        p = blend(p_ens, unc, pl, dec["lam"])
    keep = apply_rule(si, ti, p, dec)
    keep0 = apply_rule(si, ti, p_ens, ens_dec)            # plain ensemble, for comparison
    changed = np.unique(si[keep != keep0])
    print(f"  links: plain ensemble {keep0.sum():,} -> now {keep.sum():,}; S1 with a changed list {len(changed):,} "
          f"({len(changed) / len(s1):.2%})", flush=True)
    out = config.PROJECT_ROOT / out_dir
    out.mkdir(parents=True, exist_ok=True)
    s1_ids, t_ids = s1["id"].to_numpy(), t["id"].to_numpy()
    write_id_lists(out / "candidate_pairs.tsv", s1_ids, s1_ids[si], t_ids[ti], "candidate_entity_ids")
    res = write_id_lists(out / "matching_results.tsv", s1_ids, s1_ids[si[keep]], t_ids[ti[keep]], "matched_entity_ids")
    np.save(out / "llm_probs.npy", p)
    print(f"done in {time.time() - t0:.0f}s: {keep.sum():,} links, {(res['matched_entity_ids'] == '').mean():.1%} empty -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["val", "test"])
    ap.add_argument("b_file")
    ap.add_argument("--models", default="llm_model", help="comma-separated model folders in WORK_DIR (scores averaged)")
    ap.add_argument("--lo", type=float, default=0.02)
    ap.add_argument("--hi", type=float, default=0.98)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--ours-probs", default="test_probs_stage2_r2.npy")
    ap.add_argument("--out-dir", default="output_llm")
    ap.add_argument("--skip-country", default=None, help="test: leave this country's pairs at the ensemble probability")
    a = ap.parse_args()
    if a.mode == "val":
        run_val(a.b_file, a.models.split(","), a.lo, a.hi, a.batch)
    else:
        run_test(a.b_file, a.ours_probs, a.out_dir, a.skip_country, a.batch)
