"""Stage 14: second, larger multilingual cross-encoder (CE2).

Model : BAAI/bge-reranker-base (MIT, 278M, XLM-RoBERTa, already pretrained as a pair reranker;
        multilingual, so it knows French words). Keeps its pretrained 1-logit head.
Data  : one training run with France included from the start (France text uses the
        department -> region address fix):
          US/India  : mtr-fold candidate pairs, positives + hardest negatives by bi-encoder cosine
          France    : round-2 pseudo-labels (agreed by two France-adapted pipelines, incl. the
                      lead's S1-S1 rows), our S1-S1 look-alike negatives (certain: S1 is
                      deduplicated), synthetic noisy copies (positives) and look-alikes with
                      house number +-1..3 and one business word swapped (negatives)
        random order swap, 1 epoch, BCE, bf16, DataParallel on all GPUs.
Output: BER_WORK/crossenc2 (or crossenc2_smoke with --smoke) + checks vs the v4 cross-encoder.
Use --smoke first: ~50k pairs, prints training / inference throughput and GPU memory.
--all uses every available pair (all mtr candidates, all pseudo-labels, all S1-S1 look-alikes,
one synthetic copy + one look-alike per France S1). Checkpoints every --ckpt-every steps;
--max-hours stops training cleanly (the last checkpoint / final save is usable).
"""
import argparse
import json
import os
import time

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import s11_france_ce as s11  # noqa: E402
import s12_france_fix as s12  # noqa: E402
import s13_france_da as s13  # noqa: E402
import s8_stage2 as s8  # noqa: E402
from biencoder import amp_dtype, grad_scaler  # noqa: E402
from common import LEGAL_SET, log, wpath  # noqa: E402
from s9_cross_encoder import build_model, loader, score, texts  # noqa: E402

CE2_BASE = "BAAI/bge-reranker-base"


def train_ce(ta, tb, lab, args, torch, out):
    model, tok = build_model(args.base, torch)
    model = model.cuda().train()
    ng = torch.cuda.device_count()
    dp = torch.nn.DataParallel(model) if ng > 1 else model
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = (len(lab) + args.batch - 1) // args.batch
    warm = max(1, int(0.05 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * max(0.0, (steps - s) / max(1, steps - warm)))
    lossf = torch.nn.BCEWithLogitsLoss()
    scaler = grad_scaler()
    labt = torch.from_numpy(lab)
    order = np.random.default_rng(1).permutation(len(lab))
    log(f"CE2 training {len(lab):,} pairs, {steps} steps on {ng} GPU(s), lr {args.lr}, {amp_dtype()}")
    t0 = time.time()
    stopped = False
    for step, (ix, ids, am, tt) in enumerate(loader(tok, ta, tb, order, args.batch, args.max_len,
                                                      args.workers, torch), 1):
        lg = dp(ids.cuda(non_blocking=True), am.cuda(non_blocking=True), tt.cuda(non_blocking=True))
        yb = labt[torch.from_numpy(ix)].to(lg.device)
        loss = lossf(lg, yb)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        if step % 100 == 0 or step in (1, 20):
            el = time.time() - t0
            acc = ((lg > 0).float() == yb).float().mean().item()
            mem = max(torch.cuda.max_memory_allocated(i) for i in range(ng)) / 2 ** 30
            log(f"step {step}/{steps} loss {loss.item():.4f} acc {acc:.4f} | "
                f"{step * args.batch / el:.0f} pairs/s | GPU mem {mem:.1f} GB | "
                f"eta {el / step * (steps - step) / 60:.1f} min")
        if step % args.ckpt_every == 0:
            model.m.save_pretrained(out)
            tok.save_pretrained(out)
            log(f"checkpoint saved at step {step}")
        if time.time() - t0 > args.max_hours * 3600:
            log(f"time budget {args.max_hours} h reached at step {step}/{steps}; stopping")
            stopped = True
            break
    if stopped:
        log("NOTE: stopped early; the learning rate had not fully decayed")
    model.m.save_pretrained(out)
    tok.save_pretrained(out)
    log(f"saved {out} ({(time.time() - t0) / 60:.1f} min)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=CE2_BASE)
    ap.add_argument("--pseudo", default="pseudo_fr_r2_ids.tsv.gz")
    ap.add_argument("--scale", type=float, default=1.0, help="multiply all sample counts")
    ap.add_argument("--n-pos", type=int, default=600_000, help="US/India positives")
    ap.add_argument("--n-neg", type=int, default=1_000_000, help="US/India hard negatives")
    ap.add_argument("--n-fr-pseudo", type=int, default=600_000, help="France pseudo pairs (balanced)")
    ap.add_argument("--n-fr-s1lead", type=int, default=100_000, help="lead's S1-S1 rows")
    ap.add_argument("--n-s1neg", type=int, default=100_000, help="our France S1-S1 negatives")
    ap.add_argument("--n-syn", type=int, default=150_000, help="synthetic positives and ghosts each")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--infer-batch", type=int, default=1024)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--country", default="France")
    ap.add_argument("--smoke", action="store_true", help="tiny run to measure speed and memory")
    ap.add_argument("--all", action="store_true", help="use every available pair (no sampling)")
    ap.add_argument("--max-hours", type=float, default=7.0, help="stop training after this long")
    ap.add_argument("--ckpt-every", type=int, default=2000, help="save a checkpoint every N steps")
    args = ap.parse_args()
    if args.smoke:
        args.scale, args.all = 0.02, False
    sc = lambda n: max(200, int(n * args.scale))  # noqa: E731
    import torch
    rng = np.random.default_rng(14)
    out = wpath("crossenc2_smoke" if args.smoke else "crossenc2")

    # ---------------- US/India pairs (mtr fold), like s9
    recs = pd.read_pickle(wpath("train_recs.pkl"))
    d = np.load(wpath("train_pairs.npz"))
    names = json.load(open(wpath("feature_names.json")))
    X = np.load(wpath("train_X.npy"), mmap_mode="r")
    tr = np.where(~d["is_val"].astype(bool))[0]
    y = d["y"][tr]
    cos = np.asarray(X[tr, names.index("cos")], np.float32)
    if args.all:
        pos, neg = tr[y == 1], tr[y == 0]
    else:
        pos = rng.choice(tr[y == 1], sc(args.n_pos), replace=False)
        nn = sc(args.n_neg)
        neg = rng.choice(tr[y == 0][np.argsort(-cos[y == 0])[:2 * nn]], nn, replace=False)
    sel = np.concatenate([pos, neg])
    ta_u, tb_u = texts(recs, d["a"][sel]), texts(recs, d["b"][sel])
    lab_u = d["y"][sel].astype(np.float32)
    del X

    # US/India check sample: validation re-score set, compared with the v4 cross-encoder
    a, b, yv, X1, p1, R = s8.val_stage1()
    del X1
    ce1_val = s8.load_ce("ce_val.npy", len(R))
    vs = np.sort(rng.choice(len(R), min(sc(2_000_000) if args.smoke else 100_000, len(R)), replace=False))
    va, vb, vy = texts(recs, a[R][vs]), texts(recs, b[R][vs]), yv[R][vs]
    del recs

    # ---------------- France pairs on department->region fixed text
    trecs = pd.read_pickle(wpath("test_recs.pkl"))
    s12.renormalize_country(trecs, args.country)
    idx = pd.Index(trecs.entity_id.values)
    ps = s11.read_pseudo(args.pseudo)
    lead_s1 = ps.t_id.str.startswith("S1-").values
    pa, pb = idx.get_indexer(ps.s1_id.values), idx.get_indexer(ps.t_id.values)
    ok = (pa >= 0) & (pb >= 0)
    py = ps.y.values
    take = []
    for m, n in (((~lead_s1) & ok & (py == 1), sc(args.n_fr_pseudo) // 2),
                 ((~lead_s1) & ok & (py == 0), sc(args.n_fr_pseudo) // 2),
                 (lead_s1 & ok, sc(args.n_fr_s1lead))):
        w = np.where(m)[0]
        take.append(w if args.all else rng.choice(w, min(n, len(w)), replace=False))
    take = np.concatenate(take)
    ta_p, tb_p, lab_p = texts(trecs, pa[take]), texts(trecs, pb[take]), py[take].astype(np.float32)

    na, nb = s11.s1_negatives(trecs, args.country, 10 ** 8 if args.all else sc(args.n_s1neg), rng)
    ta_n, tb_n = texts(trecs, na), texts(trecs, nb)

    fr1 = np.where((trecs.src.values == 1) & (trecs.country.astype(str).values == args.country))[0]
    t_fr1 = texts(trecs, fr1)
    cnt = pd.Series(" ".join(trecs.name_core.values[fr1]).split()).value_counts()
    vocab = [w for w, c in cnt.items() if c >= 20 and len(w) >= 3 and w not in LEGAL_SET][:3000]
    fr1 = np.where((trecs.src.values == 1) & (trecs.country.astype(str).values == args.country))[0] \
        if args.all else fr1
    ns = len(fr1) if args.all else sc(args.n_syn)
    si = rng.choice(len(fr1), ns, replace=True)
    syn_a = t_fr1[si]
    syn_b = np.array([s13.noisy_copy(t, rng) for t in syn_a], dtype=object)
    g = [(t_fr1[i], s13.ghost(t_fr1[i], rng, vocab)) for i in rng.choice(len(fr1), 2 * ns, replace=True)]
    g = [(x, z) for x, z in g if z is not None][:ns]
    gh_a = np.array([x for x, _ in g], dtype=object)
    gh_b = np.array([z for _, z in g], dtype=object)
    del trecs

    groups = {"US/India": (ta_u, tb_u, lab_u), "FR pseudo": (ta_p, tb_p, lab_p),
              "FR S1-S1": (ta_n, tb_n, np.zeros(len(ta_n), np.float32)),
              "FR synthetic pos": (syn_a, syn_b, np.ones(len(syn_a), np.float32)),
              "FR ghosts": (gh_a, gh_b, np.zeros(len(gh_a), np.float32))}
    hold = {}
    TA, TB, LAB = [], [], []
    for k, (x1, x2, l) in groups.items():
        h = rng.random(len(l)) < (0.0 if k == "US/India" else 0.03)
        hold[k] = (x1[h], x2[h], l[h])
        TA.append(x1[~h])
        TB.append(x2[~h])
        LAB.append(l[~h])
        log(f"  {k}: train {(~h).sum():,} (pos share {l[~h].mean():.3f}) | held out {h.sum():,}")
    ta, tb, lab = np.concatenate(TA), np.concatenate(TB), np.concatenate(LAB).astype(np.float32)
    sw = rng.random(len(lab)) < 0.5
    ta, tb = np.where(sw, tb, ta), np.where(sw, ta, tb)

    train_ce(ta, tb, lab, args, torch, out)

    # ---------------- checks
    m, tok = s11.load_scorer(out, torch)
    t0 = time.time()
    c = score(m, tok, va, vb, args, torch)
    log(f"CE2 inference {len(va) / (time.time() - t0):.0f} pairs/s")
    log(f"CHECK US/India validation sample ({len(vs):,}): acc CE1(v4) "
        f"{((ce1_val[vs] >= .5) == vy).mean():.4f} | CE2 {((c >= .5) == vy).mean():.4f}")
    for k, (x1, x2, l) in hold.items():
        if len(l):
            ck = score(m, tok, x1, x2, args, torch)
            log(f"CHECK held-out {k} ({len(l):,}): CE2 acc {((ck >= .5) == l).mean():.4f}")
    if args.smoke:
        full = len(sel) / args.scale + (args.n_fr_pseudo + args.n_fr_s1lead + args.n_s1neg + 2 * args.n_syn)
        log(f"SMOKE done. Full run would train on ~{full / 1e6:.2f}M pairs; use the pairs/s above "
            f"to estimate time, and ~8.5M pairs of scoring in s15.")


if __name__ == "__main__":
    main()
