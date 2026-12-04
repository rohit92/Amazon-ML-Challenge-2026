"""Stage 9: transformer cross-encoder (deep pair model), used as a stage-2 feature.

Input  : "[CLS] S1 name | S1 address [SEP] candidate name | candidate address [SEP]"
         (normalised / transliterated text from s1_prep)
Model  : sentence-transformers/all-MiniLM-L12-v2 (Apache-2.0, 33M params) + 1-logit head,
         fine-tuned with BCE on labelled candidate pairs of the matcher-training S1 fold
         ('mtr'): all sampled positives + hard negatives (highest bi-encoder cosine).
Scoring: only plausible pairs (stage-1 p >= P_LO), for the validation fold and test.
Output : ce_val.npy (aligned with s8's validation re-score set) and ce_test.npy (aligned
         with test_s2.npz['r']); s8_stage2.py picks them up automatically.
"""
import argparse
import json
import os
import time

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from biencoder import amp_dtype, grad_scaler  # noqa: E402
from common import log, wpath  # noqa: E402

BASE = "sentence-transformers/all-MiniLM-L12-v2"


def texts(recs, idx):
    return recs.name_n.values[idx].astype(object) + " | " + recs.addr_n.values[idx].astype(object)


def build_model(path, torch):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    class CE(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, input_ids, attention_mask, token_type_ids):
            with torch.autocast("cuda", dtype=amp_dtype(), enabled=input_ids.is_cuda):
                out = self.m(input_ids=input_ids, attention_mask=attention_mask,
                             token_type_ids=token_type_ids).logits
            return out.float().squeeze(-1)

    tok = AutoTokenizer.from_pretrained(path)
    m = AutoModelForSequenceClassification.from_pretrained(path, num_labels=1)
    return CE(m), tok



def loader(tok, ta, tb, order, batch, max_len, workers, torch):
    def collate(ix):
        ix = np.asarray(ix)
        e = tok(ta[ix].tolist(), tb[ix].tolist(), padding=True, truncation=True,
                max_length=max_len, return_tensors="pt")
        tt = e.get("token_type_ids", torch.zeros_like(e["input_ids"]))
        return ix, e["input_ids"], e["attention_mask"], tt
    return torch.utils.data.DataLoader(order, batch_size=batch, shuffle=False, collate_fn=collate,
                                       num_workers=workers, pin_memory=True, drop_last=False)


def score(model, tok, ta, tb, args, torch):
    """Probabilities for pairs (ta[i], tb[i]); pairs are length-sorted to minimise padding."""
    n = len(ta)
    out = np.zeros(n, np.float32)
    if n == 0:
        return out
    ln = np.fromiter((len(x) + len(y) for x, y in zip(ta, tb)), np.int32, n)
    order = np.argsort(ln, kind="stable")
    model.eval()
    t0 = time.time()
    with torch.inference_mode():
        for i, (ix, ids, am, tt) in enumerate(loader(tok, ta, tb, order, args.infer_batch,
                                                      args.max_len, args.workers, torch)):
            lg = model(ids.cuda(non_blocking=True), am.cuda(non_blocking=True),
                       tt.cuda(non_blocking=True))
            out[ix] = torch.sigmoid(lg).cpu().numpy()
            if i % 500 == 0:
                done = min(n, (i + 1) * args.infer_batch)
                log(f"    scored {done:,}/{n:,} ({done / max(1e-9, time.time() - t0):.0f} pairs/s)")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--n-pos", type=int, default=800_000)
    ap.add_argument("--n-neg", type=int, default=1_200_000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--infer-batch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--skip-train", action="store_true")
    args = ap.parse_args()

    import torch
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    mdir = wpath("crossenc")

    # ---------------- training pairs (mtr fold only; never the validation S1s)
    recs = pd.read_pickle(wpath("train_recs.pkl"))
    d = np.load(wpath("train_pairs.npz"))
    if not args.skip_train:
        names = json.load(open(wpath("feature_names.json")))
        X = np.load(wpath("train_X.npy"), mmap_mode="r")
        tr = np.where(~d["is_val"].astype(bool))[0]
        y = d["y"][tr]
        cos = np.asarray(X[tr, names.index("cos")], np.float32)
        pos = tr[y == 1]
        neg = tr[y == 0]
        negc = cos[y == 0]
        pos = rng.choice(pos, min(args.n_pos, len(pos)), replace=False)
        hard = neg[np.argsort(-negc)[:2 * args.n_neg]]
        neg = rng.choice(hard, min(args.n_neg, len(hard)), replace=False)
        sel = np.concatenate([pos, neg])
        rng.shuffle(sel)
        ta, tb = texts(recs, d["a"][sel]), texts(recs, d["b"][sel])
        lab = d["y"][sel].astype(np.float32)
        log(f"cross-encoder training pairs: {len(sel):,} (pos {int(lab.sum()):,})")

        model, tok = build_model(args.base, torch)
        model = model.cuda().train()
        ng = torch.cuda.device_count()
        dp = torch.nn.DataParallel(model) if ng > 1 else model
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
        steps = args.epochs * ((len(sel) + args.batch - 1) // args.batch)
        warm = max(1, int(0.05 * steps))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1.0, (s + 1) / warm) * max(0.0, (steps - s) / max(1, steps - warm)))
        lossf = torch.nn.BCEWithLogitsLoss()
        scaler = grad_scaler()
        log(f"mixed precision: {amp_dtype()}")
        labt = torch.from_numpy(lab)
        step, t0 = 0, time.time()
        for ep in range(args.epochs):
            order = rng.permutation(len(sel))
            for ix, ids, am, tt in loader(tok, ta, tb, order, args.batch, args.max_len,
                                          args.workers, torch):
                lg = dp(ids.cuda(non_blocking=True), am.cuda(non_blocking=True),
                        tt.cuda(non_blocking=True))
                yb = labt[torch.from_numpy(ix)].to(lg.device)
                loss = lossf(lg, yb)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                step += 1
                if step % 100 == 0 or step == 1:
                    acc = ((lg > 0).float() == yb).float().mean().item()
                    el = time.time() - t0
                    log(f"ep {ep} step {step}/{steps} loss {loss.item():.4f} acc {acc:.4f} "
                        f"eta {el / step * (steps - step) / 60:.1f} min")
        model.m.save_pretrained(mdir)
        tok.save_pretrained(mdir)
        log(f"saved cross-encoder to {mdir}")
        del ta, tb, X

    model, tok = build_model(mdir, torch)
    model = model.cuda()
    ng = torch.cuda.device_count()
    dp = torch.nn.DataParallel(model) if ng > 1 else model

    # ---------------- validation re-score set (same definition as s8)
    from s8_stage2 import val_stage1
    a, b, y, X1, p1, R = val_stage1()
    del X1
    log(f"scoring validation pairs: {len(R):,}")
    ce = score(dp, tok, texts(recs, a[R]), texts(recs, b[R]), args, torch)
    np.save(wpath("ce_val.npy"), ce)
    yr = y[R]
    log(f"cross-encoder alone on val re-score set: acc {((ce >= 0.5) == yr).mean():.4f} "
        f"| precision {yr[ce >= 0.5].mean():.4f} | recall {(ce[yr == 1] >= 0.5).mean():.4f}")
    del recs

    # ---------------- test re-score set
    recs = pd.read_pickle(wpath("test_recs.pkl"))
    C = np.load(wpath("test_cands.npz"))
    r = np.load(wpath("test_s2.npz"))["r"]
    A, B = C["a"][r].astype(np.int64), C["b"][r].astype(np.int64)
    log(f"scoring test pairs: {len(r):,}")
    np.save(wpath("ce_test.npy"), score(dp, tok, texts(recs, A), texts(recs, B), args, torch))
    log("done")


if __name__ == "__main__":
    main()
