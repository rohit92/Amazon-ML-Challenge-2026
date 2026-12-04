"""Unique-name rule for S2/S3 records WITHOUT an address.

In train, 97.7% of address-less records are a true copy of some S1 (distractors always have an
address), and when the record's normalized name (name_core: transliterated, lower-case, legal words
dropped; word order ignored) equals the name of exactly ONE Source-1 record of the same country,
that S1 is its owner 96.4% of the time. The model, which judges pairs one at a time, gives many of
them a low probability (the name is its only evidence), so they stay unlinked.

Rule: for such a record, link it to that unique S1
    add   only if the record is not linked to any S1 yet
    move  also if it is linked to a different S1 (the old link is dropped)

  val : simulated on the S1 held out in both pipelines (labels) -> F0.5 before / after, per mode
  test: applies the rule to the A+B ensemble and writes the submission files

Usage: python empty_exact.py val  B_VAL.tsv.gz  [--ours part3_stage2.parquet] [--decision ensemble_decision.json]
       python empty_exact.py test B_TEST.tsv.gz [--ours-probs test_probs_stage2_r2.npy] [--decision ...]
                              --mode add|move --out-dir output_exact
"""
import argparse
import json

import numpy as np
import pandas as pd

import config
from blocking import load_split
from decide import apply_rule, f05_from_masks, write_id_lists
from empty_check import union
from evaluate import load_ground_truth_pairs
from train import PARAMS_PATH, distractor_mask

W_DISTRACTOR = 1.9


def name_keys(df: pd.DataFrame) -> np.ndarray:
    core = df["name_core"].fillna("").str.split().map(lambda w: " ".join(sorted(set(w))))
    return np.where(core.str.len() > 0, df["country"].astype(str).to_numpy() + "|" + core.to_numpy(), "")


def unique_owner(s1: pd.DataFrame, t: pd.DataFrame):
    """For every address-less record: index of the ONLY S1 with the same name key, else -1."""
    empty = (t["addr"].fillna("").str.strip() == "").to_numpy()
    k1 = pd.Series(name_keys(s1))
    k1 = k1[k1 != ""]
    cnt = k1.value_counts()
    uniq = pd.Series(k1.index.to_numpy(), index=k1.to_numpy())
    uniq = uniq[uniq.index.isin(cnt.index[cnt == 1])]
    owner = np.full(len(t), -1, dtype=np.int64)
    ei = np.flatnonzero(empty)
    kt = pd.Series(name_keys(t.iloc[ei]))
    owner[ei] = kt.map(uniq).fillna(-1).astype(np.int64).to_numpy()
    print(f"address-less records {empty.sum():,}, with a unique-name S1 {(owner >= 0).sum():,}", flush=True)
    return owner


def apply_unique_rule(si, ti, keep, owner, mode, allowed_s1=None):
    """-> (si, ti, keep, added_mask) with the rule's links added (new pairs appended at the end)."""
    nt = np.int64(len(owner))
    tt = np.flatnonzero(owner >= 0)
    if allowed_s1 is not None:
        tt = tt[allowed_s1[owner[tt]]]
    linked_to = np.full(len(owner), -1, dtype=np.int64)
    linked_to[ti[keep]] = si[keep]
    cur = linked_to[tt]
    todo = tt[(cur == -1) | ((mode == "move") & (cur != owner[tt]))]
    keys = si.astype(np.int64) * nt + ti
    want = owner[todo] * nt + todo
    order = np.argsort(keys)
    pos = np.searchsorted(keys, want, sorter=order)
    pos = np.minimum(pos, len(keys) - 1)
    hit = keys[order[pos]] == want
    keep = keep.copy()
    if mode == "move":                                   # drop the record's current (other) link
        drop = np.isin(ti, todo) & keep
        if allowed_s1 is not None:                       # val: owner outside the evaluated S1 -> link leaves
            out_t = np.flatnonzero(owner >= 0)
            out_t = out_t[~allowed_s1[owner[out_t]]]
            drop |= np.isin(ti, out_t) & keep
            print(f"  move: links of records whose unique S1 is outside the evaluated set dropped "
                  f"{(np.isin(ti, out_t) & keep).sum():,}", flush=True)
        keep[drop] = False
    keep[order[pos[hit]]] = True
    new_s1, new_t = owner[todo[~hit]], todo[~hit]
    si2 = np.r_[si, new_s1]
    ti2 = np.r_[ti, new_t]
    keep2 = np.r_[keep, np.ones(len(new_t), dtype=bool)]
    added = np.zeros(len(si2), dtype=bool)
    added[order[pos[hit]]] = True
    added[len(si):] = True
    print(f"  rule ({mode}): records eligible {len(tt):,} | already on their unique S1 {(cur == owner[tt]).sum():,} | "
          f"unlinked -> linked {(cur[np.isin(tt, todo)] == -1).sum():,} | moved {(cur[np.isin(tt, todo)] >= 0).sum():,} "
          f"| new candidate pairs {len(new_t):,}", flush=True)
    return si2, ti2, keep2, added


def run_val(b_val, ours_file, decision):
    ens = json.loads((config.WORK_DIR / decision).read_text())
    dec = json.loads(PARAMS_PATH.read_text())
    s1, t = load_split("train", ["id", "country", "name_core"])
    t["addr"] = load_split("train", ["addr"])[1]["addr"]
    gt = load_ground_truth_pairs()
    nt = np.int64(len(t))
    lo = dec["train_frac"] + dec["valid_frac"]
    u = np.random.default_rng(config.SEED).random(len(s1))
    th = pd.read_csv(b_val, sep="\t")
    common = pd.Index(s1["id"][(u >= lo) & (u < lo + 0.1)]).intersection(pd.Index(th["s1_id"].unique()))
    s1_ix, t_ix = pd.Index(s1["id"]), pd.Index(t["id"])
    p3 = pd.read_parquet(config.WORK_DIR / ours_file)
    p3 = p3[s1_ix.take(p3["s1"].to_numpy()).isin(common)]
    ours = pd.Series(p3["q"].to_numpy(), index=p3["s1"].to_numpy(np.int64) * nt + p3["t"].to_numpy(np.int64))
    th = th[th["s1_id"].isin(common)]
    theirs = pd.Series(th["p_final"].to_numpy(), index=s1_ix.get_indexer(th["s1_id"]).astype(np.int64) * nt
                       + t_ix.get_indexer(th["t_id"]).astype(np.int64)).groupby(level=0).max()
    keys, p = union(ours.groupby(level=0).max(), theirs, ens["w_ours"], t, nt, ens)
    si, ti = keys // nt, keys % nt
    keep = apply_rule(si, ti, p, ens)

    gtc = gt[gt["s1_id"].isin(common)]
    gkeys = s1_ix.get_indexer(gtc["s1_id"]).astype(np.int64) * nt + t_ix.get_indexer(gtc["t_id"]).astype(np.int64)
    dmask = distractor_mask(t, gt)
    ids = pd.Index(common)
    n_true = gtc.groupby("s1_id").size().reindex(ids, fill_value=0).to_numpy()
    ev = np.ones(len(ids), dtype=bool)
    in_common = np.zeros(len(s1), dtype=bool)
    in_common[s1_ix.get_indexer(common)] = True

    def score(si_, ti_, keep_):
        k = si_ * nt + ti_
        y = np.isin(k, gkeys)
        w = np.where(~y & dmask[ti_], W_DISTRACTOR, 1.0)
        g = ids.get_indexer(s1["id"].to_numpy()[si_])
        return f05_from_masks(g, y.astype(np.int8), keep_, n_true, ev, w), y

    base, _ = score(si, ti, keep)
    print(f"VAL common S1 {len(ids):,}: weighted F0.5 without rule {base:.5f}", flush=True)
    owner = unique_owner(s1, t)
    for mode in ("add", "move"):
        si2, ti2, keep2, added = apply_unique_rule(si, ti, keep, owner, mode, allowed_s1=in_common)
        f, y2 = score(si2, ti2, keep2)
        print(f"  {mode}: precision of the rule's links {y2[added].mean():.3f} ({added.sum():,} links) -> "
              f"weighted F0.5 {f:.5f} (gain {f - base:+.5f})", flush=True)


def run_test(b_test, ours_probs, decision, mode, out_dir):
    ens = json.loads((config.WORK_DIR / decision).read_text())
    s1, t = load_split("test", ["id", "country", "name_core"])
    t["addr"] = load_split("test", ["addr"])[1]["addr"]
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
    keys, p = union(ours, theirs, ens["w_ours"], t, nt, ens)
    si, ti = keys // nt, keys % nt
    keep = apply_rule(si, ti, p, ens)
    print(f"TEST: ensemble links {keep.sum():,}", flush=True)
    owner = unique_owner(s1, t)
    ctry = t["country"].astype(str).to_numpy()
    for cn in ("US", "India", "France"):
        m = owner >= 0
        print(f"  {cn}: address-less records with a unique-name S1 {(m & (ctry == cn)).sum():,}")
    si2, ti2, keep2, added = apply_unique_rule(si, ti, keep, owner, mode)
    out = config.PROJECT_ROOT / out_dir
    out.mkdir(parents=True, exist_ok=True)
    s1_ids, t_ids = s1["id"].to_numpy(), t["id"].to_numpy()
    write_id_lists(out / "candidate_pairs.tsv", s1_ids, s1_ids[si2], t_ids[ti2], "candidate_entity_ids")
    res = write_id_lists(out / "matching_results.tsv", s1_ids, s1_ids[si2[keep2]], t_ids[ti2[keep2]],
                         "matched_entity_ids")
    print(f"done: {keep2.sum():,} links (was {keep.sum():,}), {(res['matched_entity_ids'] == '').mean():.1%} empty -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("split", choices=["val", "test"])
    ap.add_argument("b_file")
    ap.add_argument("--ours", default="part3_stage2.parquet")
    ap.add_argument("--ours-probs", default="test_probs_stage2_r2.npy")
    ap.add_argument("--decision", default="ensemble_decision.json")
    ap.add_argument("--mode", choices=["add", "move"], default="add")
    ap.add_argument("--out-dir", default="output_exact")
    a = ap.parse_args()
    if a.split == "val":
        run_val(a.b_file, a.ours, a.decision)
    else:
        run_test(a.b_file, a.ours_probs, a.decision, a.mode, a.out_dir)
