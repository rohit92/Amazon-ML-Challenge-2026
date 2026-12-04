"""Address rule for S2/S3 records whose NAME carries no usable signal (type_check.py types):
  short : a single 2-5 letter token (acronym such as "CL" for "Comité de Lavoir")
  brand : no name word occurs in any Source-1 name of the country (invented brand, website, garble)
In train 98.8% / 95.6% of them are true copies of some S1 (look-alike distractors are always built
from a real name), so their owner is decided by the ADDRESS. The ensemble links 91-98% of them in
US / India but only 48% / 79% in France (no French labels, so the models stay unsure there).

Rule: for such a record take its S1 candidate with the highest address cosine (over the FULL blocking
candidate set, i.e. against every S1 of the country); if that cosine >= A, it beats the record's
second-best S1 by >= M and the first house numbers agree, link the record to that S1 when the
output has not linked it anywhere yet.

  val : precision of the rule on ALL train records of these types (every S1 competes, labels), and the
        F0.5 change on the S1 held out in both pipelines, for a grid of A / M
  test: adds the rule's links to a finished output folder

Usage: python brand_rule.py val  B_VAL.tsv.gz [--ours part3_stage2_ts.parquet --decision ensemble_decision_ts.json]
       python brand_rule.py test --base-out output_mix --out-dir output_mix_brand --a 0.6 --m 0.2 [--min-prec 0.9]
"""
import argparse
import json

import numpy as np
import pandas as pd

import config
from blocking import load_split
from decide import apply_rule, f05_from_masks
from empty_check import union
from evaluate import load_ground_truth_pairs
from train import PARAMS_PATH, distractor_mask
from type_check import record_types

GRID_A = (0.5, 0.6, 0.7, 0.8)
GRID_M = (0.05, 0.1, 0.2, 0.3)
W_DISTRACTOR = 1.9


def best_address_s1(split, hn_first=False, with_scope=False):
    """For every short/brand record: best S1 by address cosine, that cosine, margin over the 2nd best,
    and whether the first house numbers agree. Returns a DataFrame indexed by record index
    (with_scope: also the (s1, t) arrays of every candidate pair the rule compared).
    hn_first: rank only the candidates whose first house number equals the record's (France's S1s sit
    densely on a few streets, so #64 / #66 / #68 of one street have near-equal address cosines; the
    house number is what tells them apart)."""
    _, typ = record_types(split)
    special = np.isin(typ, ["short", "brand"])
    c = pd.read_parquet(config.WORK_DIR / f"{split}_cands.parquet", columns=["s1", "t", "cos_addr"])
    c = c[special[c["t"].to_numpy()]]
    s1n, tn = load_split(split, ["addr_nums"])
    n1 = s1n["addr_nums"].fillna("").str.split(" ", n=1).str[0].to_numpy()
    n2 = tn["addr_nums"].fillna("").str.split(" ", n=1).str[0].to_numpy()
    eq = (n1[c["s1"].to_numpy()] == n2[c["t"].to_numpy()]) & (n2[c["t"].to_numpy()] != "")
    if hn_first:
        c = c[eq]
    c = c.sort_values(["t", "cos_addr"], ascending=[True, False], kind="stable")
    rank = c.groupby("t").cumcount().to_numpy()
    b = c[rank == 0].set_index("t")
    s = c[rank == 1].set_index("t")["cos_addr"]
    b["second"] = s.reindex(b.index).fillna(0.0)
    b["margin"] = b["cos_addr"] - b["second"]
    b["hn_eq"] = (n1[b["s1"].to_numpy()] == n2[b.index.to_numpy()]) & (n2[b.index.to_numpy()] != "")
    b["type"] = typ[b.index.to_numpy()]
    if with_scope:
        return b, (c["s1"].to_numpy(np.int64), c["t"].to_numpy(np.int64))
    return b


def rule_pairs(b, a, m):
    r = b[(b["cos_addr"] >= a) & (b["margin"] >= m) & b["hn_eq"]]
    return r["s1"].to_numpy(np.int64), r.index.to_numpy(np.int64)


def run_val(b_val, ours_file, decision, hn_first=False):
    b = best_address_s1("train", hn_first)
    s1, t = load_split("train", ["id"])
    gt = load_ground_truth_pairs()
    nt = np.int64(len(t))
    s1_ix, t_ix = pd.Index(s1["id"]), pd.Index(t["id"])
    gkeys_all = s1_ix.get_indexer(gt["s1_id"]).astype(np.int64) * nt + t_ix.get_indexer(gt["t_id"]).astype(np.int64)
    print(f"train short/brand records with candidates: {len(b):,} ({(b['type'] == 'short').sum():,} short)")
    print("PRECISION of the rule on ALL train records (owner == best-address S1), coverage:")
    for a in GRID_A:
        for m in GRID_M:
            rs, rt = rule_pairs(b, a, m)
            ok = np.isin(rs * nt + rt, gkeys_all)
            print(f"  A={a} M={m}: fires {len(rt):,} ({len(rt) / len(b):.2f} of the records), precision {ok.mean():.4f}")

    # F0.5 change on the common held-out S1 (ensemble + rule, add mode)
    ens = json.loads((config.WORK_DIR / decision).read_text())
    dec = json.loads(PARAMS_PATH.read_text())
    t_addr = load_split("train", ["addr"])[1]
    t["addr"] = t_addr["addr"]
    lo = dec["train_frac"] + dec["valid_frac"]
    u = np.random.default_rng(config.SEED).random(len(s1))
    th = pd.read_csv(b_val, sep="\t")
    common = pd.Index(s1["id"][(u >= lo) & (u < lo + 0.1)]).intersection(pd.Index(th["s1_id"].unique()))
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
    linked_t = np.zeros(len(t), dtype=bool)
    linked_t[ti[keep]] = True
    print(f"\nVAL common S1 {len(ids):,}: weighted F0.5 without rule {base:.5f}")
    for a in GRID_A:
        for m in GRID_M:
            rs, rt = rule_pairs(b, a, m)
            sel = in_common[rs] & ~linked_t[rt]
            rs, rt = rs[sel], rt[sel]
            k = si * nt + ti
            want = rs * nt + rt
            hit = np.isin(k, want)
            keep2 = keep | hit
            new = ~np.isin(want, k)
            si2, ti2 = np.r_[si, rs[new]], np.r_[ti, rt[new]]
            keep2 = np.r_[keep2, np.ones(new.sum(), dtype=bool)]
            f, y2 = score(si2, ti2, keep2)
            added = np.r_[hit & ~keep, np.ones(new.sum(), dtype=bool)]
            print(f"  A={a} M={m}: adds {added.sum():,} links, precision {y2[added].mean() if added.any() else float('nan'):.3f}"
                  f" -> F0.5 {f:.5f} (gain {f - base:+.5f})", flush=True)


def run_test(base_out, out_dir, a, m, min_prec, hn_first=False):
    # rule precision on ALL train records (every S1 competes) for this A / M
    bt = best_address_s1("train", hn_first)
    s1r, tr = load_split("train", ["id"])
    gt = load_ground_truth_pairs()
    ntr = np.int64(len(tr))
    gk = pd.Index(s1r["id"]).get_indexer(gt["s1_id"]).astype(np.int64) * ntr + pd.Index(tr["id"]).get_indexer(gt["t_id"])
    rs_tr, rt_tr = rule_pairs(bt, a, m)
    p_rule = np.isin(rs_tr * ntr + rt_tr, gk).mean()
    del bt, s1r, tr, gt

    b, (scope_s1, scope_t) = best_address_s1("test", hn_first, with_scope=True)
    s1, t = load_split("test", ["id", "country", "name", "addr"])
    rs, rt = rule_pairs(b, a, m)
    src = config.PROJECT_ROOT / base_out
    res = pd.read_csv(src / "matching_results.tsv", sep="\t", dtype=str, keep_default_na=False)
    col = res.columns[1]
    owner_now = {tt: ss for ss, x in zip(res.iloc[:, 0], res[col]) for tt in x.split(",") if tt}
    t_ids, s1_ids = t["id"].to_numpy(), s1["id"].to_numpy()
    add = pd.DataFrame({"s1": s1_ids[rs], "t": t_ids[rt], "country": s1["country"].astype(str).to_numpy()[rs]})
    now = add["t"].map(owner_now)
    add["status"] = np.where(now.isna(), "unlinked", np.where(now == add["s1"], "same", "other"))
    # Almost all rule errors (1 - p_rule of the fired records) sit among the records the ensemble left
    # unlinked (it links the easy, correct ones), so the rule's precision on the unlinked ones is about
    # 1 - (1 - p_rule) / share_unlinked. Apply the rule only where that is high enough.
    print(f"rule A={a} M={m}: precision on all train records {p_rule:.4f}")
    use = []
    for cn, g in add.groupby("country"):
        r = g["status"].value_counts(normalize=True)
        r_unl = r.get("unlinked", 0.0)
        implied = 1 - (1 - p_rule) / max(r_unl, 1e-9)
        ok = implied >= min_prec
        use += [cn] if ok else []
        print(f"  {cn:8s} fired {len(g):7,} | linked to the rule's S1 {r.get('same', 0):.3f} | elsewhere "
              f"{r.get('other', 0):.3f} | unlinked {r_unl:.3f} -> implied precision {implied:.3f} "
              f"{'APPLY' if ok else 'skip'}")
    ex = add[(add["status"] == "unlinked") & add["country"].isin(use)]
    s1_by, t_by = s1.set_index("id"), t.set_index("id")
    for _, r in ex.sample(min(15, len(ex)), random_state=0).iterrows():
        print(f"    S1: {s1_by.at[r['s1'], 'name']} | {s1_by.at[r['s1'], 'addr']}\n     T: {t_by.at[r['t'], 'name']} | "
              f"{t_by.at[r['t'], 'addr']}")
    add = add[(add["status"] == "unlinked") & add["country"].isin(use)]
    print(f"rule (A={a}, M={m}) fires for {len(rs):,} records; adds {len(add):,} links to unlinked records "
          f"(by country: {add['country'].value_counts().to_dict()})")

    def append(series, extra):
        upd = series.loc[extra.index]
        series.loc[extra.index] = np.where(upd == "", extra.to_numpy(), upd + "," + extra.to_numpy())

    extra = add.groupby("s1")["t"].agg(",".join)
    cur = res.set_index(res.columns[0])[col]
    append(cur, extra)
    out = config.PROJECT_ROOT / out_dir
    out.mkdir(parents=True, exist_ok=True)
    cur.reset_index().to_csv(out / "matching_results.tsv", sep="\t", index=False, encoding="utf-8")
    # This rule is a matching step too: it compares every blocking candidate (test_cands) of the
    # short/brand records that shares the house number, so those pairs belong to the candidate set.
    scope = pd.DataFrame({"s1": s1_ids[scope_s1], "t": t_ids[scope_t]})
    scope = pd.concat([scope, add[["s1", "t"]]], ignore_index=True).drop_duplicates()
    cand = pd.read_csv(src / "candidate_pairs.tsv", sep="\t", dtype=str, keep_default_na=False)
    ccol = cand.columns[1]
    cmap = dict(zip(cand.iloc[:, 0], cand[ccol]))
    missing = scope[[tt not in cmap.get(ss, "").split(",") for ss, tt in zip(scope["s1"], scope["t"])]]
    cc = cand.set_index(cand.columns[0])[ccol]
    if len(missing):
        append(cc, missing.groupby("s1")["t"].agg(",".join))
    cc.reset_index().to_csv(out / "candidate_pairs.tsv", sep="\t", index=False, encoding="utf-8")
    n_c = int(cc.map(lambda x: len(x.split(",")) if x else 0).sum())
    print(f"-> {out} ({len(missing):,} rule-compared pairs added to candidate_pairs.tsv; "
          f"candidates now {n_c:,}, {n_c / len(cc):.1f} per S1)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("split", choices=["val", "test"])
    ap.add_argument("b_file", nargs="?")
    ap.add_argument("--ours", default="part3_stage2_ts.parquet")
    ap.add_argument("--decision", default="ensemble_decision_ts.json")
    ap.add_argument("--base-out", default="output_mix")
    ap.add_argument("--out-dir", default="output_mix_brand")
    ap.add_argument("--a", type=float, default=0.6)
    ap.add_argument("--m", type=float, default=0.1)
    ap.add_argument("--min-prec", type=float, default=0.9, help="apply per country only if implied precision >= this")
    ap.add_argument("--hn-first", action="store_true", help="rank only S1 candidates with the same house number")
    x = ap.parse_args()
    if x.split == "val":
        run_val(x.b_file, x.ours, x.decision, x.hn_first)
    else:
        run_test(x.base_out, x.out_dir, x.a, x.m, x.min_prec, x.hn_first)
