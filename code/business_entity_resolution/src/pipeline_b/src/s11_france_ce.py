"""Stage 11: France self-training of the v4 cross-encoder, then re-export test probabilities.

Pseudo-labels: France TEST pairs on which two independent pipelines agree
(y=1: both >= 0.97 and kept; y=0: both <= 0.03 among top candidates). Only the IDs and
labels are used; inputs are rebuilt from our normalised records exactly as s9 builds them.

Steps
 1. pseudo pairs (--pseudo, TSV/TSV.gz or parquet with s1_id, t_id, y); 5% of pseudo S1s held out
 2. France S1-S1 hard negatives with PERFECT labels: S1 is deduplicated, so two different S1
    records are always different businesses. Pairs sharing the same core name (same name,
    other address) or the same street (other house number / business) are sampled
 3. mixed with --n-orig positives + --n-orig hard negatives from the original CE training pool
    (mtr fold) so the model does not forget US/India
 4. fine-tune starting from BER_WORK/crossenc, lr 2e-5, --epochs 2 -> BER_WORK/crossenc_fr
 4. checks: held-out pseudo accuracy (old vs new CE) and drift on US/India validation pairs
 5. re-score ONLY France pairs of the test re-score set -> ce_test_fr.npy (US/India copied)
 6. stage-2 prediction with the UNCHANGED stage-2 model (matcher2.txt) ->
    <out-dir>/v4fr_test_final.tsv.gz (all pairs) and output_v4fr/matching_results.tsv (v4 rule)
"""
import argparse
import json
import os
import shutil
import time

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import s8_stage2 as s8  # noqa: E402
from biencoder import amp_dtype, grad_scaler  # noqa: E402
from common import apply_rule, log, wpath  # noqa: E402
from s9_cross_encoder import build_model, loader, score, texts  # noqa: E402


def read_pseudo(path):
    if path.endswith(".parquet"):
        df = pd.read_parquet(path, columns=["s1_id", "t_id", "y"])
    else:
        df = pd.read_csv(path, sep="\t", dtype={"s1_id": str, "t_id": str})
    df["y"] = df["y"].astype(np.float32)
    return df


def s1_negatives(recs, country, n_max, rng):
    """Pairs of different S1 records of one country that look alike (same core name, or same
    street with another number/business). S1 is deduplicated, so the label is always 0."""
    s1 = np.where((recs.src.values == 1) & (recs.country.astype(str).values == country))[0]
    core = recs.name_core.values[s1]
    street = pd.Series(recs.addr_n.values[s1]).str.replace(r"\d+", " ", regex=True) \
        .str.split().str.join(" ").values
    out = []
    for key in (core, street):
        k = pd.Series(key)
        ok = (k.str.len() >= 4).values
        idx, kk = s1[ok], k.values[ok]
        o = np.lexsort((rng.random(len(idx)), kk))
        idx, kk = idx[o], kk[o]
        same = kk[1:] == kk[:-1]
        out.append(np.stack([idx[:-1][same], idx[1:][same]], 1))
    P = np.unique(np.sort(np.concatenate(out), axis=1), axis=0)
    if len(P) > n_max:
        P = P[rng.choice(len(P), n_max, replace=False)]
    return P[:, 0], P[:, 1]


def finetune(ta, tb, lab, args, torch):
    model, tok = build_model(wpath(getattr(args, "base", "crossenc")), torch)
    if args.freeze_layers > 0:
        base = model.m.base_model
        for p in base.embeddings.parameters():
            p.requires_grad = False
        for layer in base.encoder.layer[:args.freeze_layers]:
            for p in layer.parameters():
                p.requires_grad = False
    params = [p for p in model.parameters() if p.requires_grad]
    log(f"trainable parameters: {sum(p.numel() for p in params):,} "
        f"(embeddings + {args.freeze_layers} lowest layers frozen)" if args.freeze_layers else
        f"trainable parameters: {sum(p.numel() for p in params):,}")
    model = model.cuda().train()
    ng = torch.cuda.device_count()
    dp = torch.nn.DataParallel(model) if ng > 1 else model
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    steps = args.epochs * ((len(lab) + args.batch - 1) // args.batch)
    warm = max(1, int(0.05 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * max(0.0, (steps - s) / max(1, steps - warm)))
    lossf = torch.nn.BCEWithLogitsLoss()
    scaler = grad_scaler()
    labt = torch.from_numpy(lab)
    rng = np.random.default_rng(1)
    log(f"fine-tuning {len(lab):,} pairs x {args.epochs} epochs = {steps} steps, lr {args.lr}, "
        f"precision {amp_dtype()}")
    t0 = time.time()

    def batches():
        for _ in range(args.epochs):
            yield from loader(tok, ta, tb, rng.permutation(len(lab)), args.batch, args.max_len,
                              args.workers, torch)

    for step, (ix, ids, am, tt) in enumerate(batches(), 1):
        lg = dp(ids.cuda(non_blocking=True), am.cuda(non_blocking=True), tt.cuda(non_blocking=True))
        yb = labt[torch.from_numpy(ix)].to(lg.device)
        loss = lossf(lg, yb)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        if step % 100 == 0 or step == 1:
            acc = ((lg > 0).float() == yb).float().mean().item()
            el = time.time() - t0
            log(f"step {step}/{steps} loss {loss.item():.4f} acc {acc:.4f} "
                f"eta {el / step * (steps - step) / 60:.1f} min")
    out = wpath(f"crossenc_fr{args.tag}")
    model.m.save_pretrained(out)
    tok.save_pretrained(out)
    log(f"saved {out}")


def load_scorer(path, torch):
    model, tok = build_model(path, torch)
    model = model.cuda()
    dp = torch.nn.DataParallel(model) if torch.cuda.device_count() > 1 else model
    return dp, tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pseudo", default="pseudo_fr_ids.tsv.gz")
    ap.add_argument("--n-orig", type=int, default=150_000, help="original positives and negatives each")
    ap.add_argument("--n-s1neg", type=int, default=100_000, help="France S1-S1 hard negatives")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--infer-batch", type=int, default=2048)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--country", default="France")
    ap.add_argument("--out-dir", default="ensemble_v4")
    ap.add_argument("--skip-train", action="store_true", help="reuse BER_WORK/crossenc_fr<tag>")
    ap.add_argument("--freeze-layers", type=int, default=0,
                    help="freeze embeddings + this many lowest transformer layers (less forgetting)")
    ap.add_argument("--tag", default="", help="suffix for all outputs, e.g. 2 -> output_v4fr2/")
    args = ap.parse_args()
    import torch
    rng = np.random.default_rng(0)

    # ---------------- pseudo pairs -> test record indices
    trecs = pd.read_pickle(wpath("test_recs.pkl"))
    idx = pd.Index(trecs.entity_id.values)
    ps = read_pseudo(args.pseudo)
    pa, pb = idx.get_indexer(ps.s1_id.values), idx.get_indexer(ps.t_id.values)
    ok = (pa >= 0) & (pb >= 0)
    log(f"pseudo pairs {len(ps):,} | found in test records {ok.sum():,} | positives {int(ps.y[ok].sum()):,}")
    pa, pb, py = pa[ok], pb[ok], ps.y.values[ok]
    us1 = np.unique(pa)
    hold_s1 = rng.choice(us1, max(1, len(us1) // 20), replace=False)
    hold = np.isin(pa, hold_s1)
    ta_p, tb_p = texts(trecs, pa), texts(trecs, pb)
    na, nb = s1_negatives(trecs, args.country, args.n_s1neg, rng)
    nhold = rng.random(len(na)) < 0.05
    ta_n, tb_n = texts(trecs, na), texts(trecs, nb)
    log(f"{args.country} S1-S1 hard negatives (certain non-matches): {len(na):,}")

    if not args.skip_train:
        # ---------------- original replay pairs (same pool as s9: mtr fold, hard negatives)
        recs = pd.read_pickle(wpath("train_recs.pkl"))
        d = np.load(wpath("train_pairs.npz"))
        names = json.load(open(wpath("feature_names.json")))
        X = np.load(wpath("train_X.npy"), mmap_mode="r")
        tr = np.where(~d["is_val"].astype(bool))[0]
        y = d["y"][tr]
        cos = np.asarray(X[tr, names.index("cos")], np.float32)
        pos = rng.choice(tr[y == 1], args.n_orig, replace=False)
        neg_pool = tr[y == 0][np.argsort(-cos[y == 0])[:4 * args.n_orig]]
        neg = rng.choice(neg_pool, args.n_orig, replace=False)
        sel = np.concatenate([pos, neg])
        ta_o, tb_o = texts(recs, d["a"][sel]), texts(recs, d["b"][sel])
        lab_o = d["y"][sel].astype(np.float32)
        del recs, X
        ta = np.concatenate([ta_p[~hold], ta_n[~nhold], ta_o])
        tb = np.concatenate([tb_p[~hold], tb_n[~nhold], tb_o])
        lab = np.concatenate([py[~hold], np.zeros(int((~nhold).sum())), lab_o]).astype(np.float32)
        log(f"training mix: pseudo {int((~hold).sum()):,} + S1-S1 negatives {int((~nhold).sum()):,} "
            f"+ original {len(sel):,}")
        finetune(ta, tb, lab, args, torch)

    # ---------------- checks
    old, tok_o = load_scorer(wpath("crossenc"), torch)
    new, tok_n = load_scorer(wpath(f"crossenc_fr{args.tag}"), torch)
    for nm, m, tk in (("old CE", old, tok_o), ("new CE", new, tok_n)):
        c = score(m, tk, ta_p[hold], tb_p[hold], args, torch)
        log(f"CHECK held-out {args.country} pseudo pairs ({hold.sum():,}) {nm}: acc "
            f"{((c >= 0.5) == py[hold]).mean():.4f} | mean p on y=1 {c[py[hold] == 1].mean():.4f} "
            f"| on y=0 {c[py[hold] == 0].mean():.4f}")
        if nhold.any():
            cn = score(m, tk, ta_n[nhold], tb_n[nhold], args, torch)
            log(f"CHECK held-out {args.country} S1-S1 negatives ({nhold.sum():,}) {nm}: "
                f"wrongly >= 0.5 {(cn >= 0.5).mean():.4f} | mean p {cn.mean():.4f}")
    a, b, yv, X1, p1, R = s8.val_stage1()
    del X1
    ce_old = np.load(wpath("ce_val.npy"))
    ce_old = ce_old[:, 0] if ce_old.ndim == 2 else ce_old
    samp = np.sort(rng.choice(len(R), min(100_000, len(R)), replace=False))
    recs = pd.read_pickle(wpath("train_recs.pkl"))
    c_new = score(new, tok_n, texts(recs, a[R][samp]), texts(recs, b[R][samp]), args, torch)
    del recs
    yr, co = yv[R][samp], ce_old[samp]
    log(f"CHECK US/India validation sample ({len(samp):,}): acc old {((co >= 0.5) == yr).mean():.4f} "
        f"new {((c_new >= 0.5) == yr).mean():.4f} | mean |new-old| {np.abs(c_new - co).mean():.4f}")

    # ---------------- re-score France test pairs, stage-2 prediction
    C = np.load(wpath("test_cands.npz"))
    A, B = C["a"].astype(np.int64), C["b"].astype(np.int64)
    r = np.load(wpath("test_s2.npz"))["r"]
    ce_t = np.load(wpath("ce_test.npy"))
    ce_t = (ce_t[:, 0] if ce_t.ndim == 2 else ce_t).astype(np.float32).copy()
    fr = trecs.country.astype(str).values[A[r]] == args.country
    log(f"re-scoring {fr.sum():,} {args.country} test pairs (of {len(r):,})")
    c_fr = score(new, tok_n, texts(trecs, A[r][fr]), texts(trecs, B[r][fr]), args, torch)
    log(f"{args.country} CE mean old {ce_t[fr].mean():.4f} -> new {c_fr.mean():.4f} | "
        f"share >= 0.5 old {(ce_t[fr] >= 0.5).mean():.4f} -> new {(c_fr >= 0.5).mean():.4f}")
    ce_t[fr] = c_fr
    np.save(wpath(f"ce_test_fr{args.tag}.npy"), ce_t)
    del old, new, trecs
    torch.cuda.empty_cache()

    recs, A, B, pf, th2 = s8.test_final_probs(ce_override=ce_t, save_name=f"test_final_fr{args.tag}.npz")
    ids = recs.entity_id.values
    s = apply_rule(A, B, pf, th2)
    from s6_predict import write_lists
    from s10_export import write_gz
    odir = f"output_v4fr{args.tag}"
    os.makedirs(odir, exist_ok=True)
    s1_order = np.where(recs.src.values == 1)[0]
    write_lists(os.path.join(odir, "matching_results.tsv"), "matched_entity_ids", s1_order, ids, A[s], B[s])
    for f in ("candidate_pairs.tsv",):
        src = os.path.join("output_v4", f)
        if os.path.exists(src):
            shutil.copy(src, os.path.join(odir, f))
    cnt = np.bincount(A[s], minlength=len(recs))[s1_order]
    ctry = recs.country.astype(str).values[s1_order]
    old_pf = np.load(wpath("test_final.npz"))["p"] if os.path.exists(wpath("test_final.npz")) else None
    prev_pf = None
    if args.tag and os.path.exists(wpath("test_final_fr.npz")):
        prev_pf = np.load(wpath("test_final_fr.npz"))["p"]
    for c in sorted(set(ctry)):
        mm = ctry == c
        log(f"  [{c}] predicted non-empty {(cnt[mm] > 0).mean():.3f} mean matches {cnt[mm].mean():.2f}")
    if old_pf is not None:
        s_old = apply_rule(A, B, old_pf, th2)
        n = len(recs)
        k_old, k_new = np.unique(A[s_old] * n + B[s_old]), np.unique(A[s] * n + B[s])
        log(f"selected pairs v4 {len(k_old):,} -> v4fr{args.tag} {len(k_new):,} | added "
            f"{len(np.setdiff1d(k_new, k_old)):,} | removed {len(np.setdiff1d(k_old, k_new)):,}")
        if prev_pf is not None:
            s_p = apply_rule(A, B, prev_pf, th2)
            k_p = np.unique(A[s_p] * n + B[s_p])
            log(f"selected pairs v4fr {len(k_p):,} -> v4fr{args.tag} {len(k_new):,} | added "
                f"{len(np.setdiff1d(k_new, k_p)):,} | removed {len(np.setdiff1d(k_p, k_new)):,}")
    os.makedirs(args.out_dir, exist_ok=True)
    write_gz(os.path.join(args.out_dir, f"v4fr{args.tag}_test_final.tsv.gz"),
             pd.DataFrame({"source1_entity_id": ids[A], "candidate_entity_id": ids[B], "p_final": pf}))
    log("done")


if __name__ == "__main__":
    main()
