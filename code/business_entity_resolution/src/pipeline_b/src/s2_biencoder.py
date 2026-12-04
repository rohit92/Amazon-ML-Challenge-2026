"""Stage 2: fine-tune the bi-encoder used for blocking.

Positives: one random (S1, matched S2/S3) pair per S1 of the 'enc' fold only (disjoint
from the S1s used to train/validate the matcher, so candidate cosines there are not
inflated). Loss: symmetric InfoNCE with in-batch negatives; batches are grouped by
country so negatives are harder. Output: BER_WORK/biencoder/
"""
import argparse
import time

import numpy as np
import pandas as pd

from biencoder import BASE_MODEL, Enc, amp_dtype, grad_scaler
from common import emb_texts, log, wpath


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=BASE_MODEL)
    ap.add_argument("--pairs", type=int, default=1_500_000)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=8e-5)
    ap.add_argument("--tau", type=float, default=0.05)
    ap.add_argument("--max-len", type=int, default=64)
    args = ap.parse_args()

    import torch
    torch.manual_seed(0)
    recs = pd.read_pickle(wpath("train_recs.pkl"))
    gt = np.load(wpath("train_gt.npz"))
    enc_s1 = np.load(wpath("train_split.npz"))["enc"]
    ga, gb = gt["a"], gt["b"]
    m = np.isin(ga, enc_s1)
    ga, gb = ga[m], gb[m]
    rng = np.random.default_rng(0)
    p = rng.permutation(len(ga))
    ga, gb = ga[p], gb[p]
    _, first = np.unique(ga, return_index=True)          # one positive per S1
    ga, gb = ga[first], gb[first]
    if len(ga) > args.pairs:
        s = rng.choice(len(ga), args.pairs, replace=False)
        ga, gb = ga[s], gb[s]
    texts = np.array(emb_texts(recs), dtype=object)
    country = recs.country.cat.codes.values[ga]
    del recs
    log(f"training pairs: {len(ga):,}")

    enc, tok = Enc.build(args.base)
    enc = enc.cuda().train()
    ng = torch.cuda.device_count()
    model = torch.nn.DataParallel(enc) if ng > 1 else enc
    opt = torch.optim.AdamW(enc.parameters(), lr=args.lr, weight_decay=0.01)

    def batches():
        order = np.lexsort((rng.random(len(ga)), country))
        bl = [order[i:i + args.batch] for i in range(0, len(order), args.batch)]
        bl = [b for b in bl if len(b) == args.batch]
        rng.shuffle(bl)
        return bl

    total = args.epochs * (len(ga) // args.batch)
    warm = max(1, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * max(0.0, (total - s) / max(1, total - warm)))
    ce = torch.nn.CrossEntropyLoss()
    scaler = grad_scaler()
    log(f"mixed precision: {amp_dtype()}")
    step, t0 = 0, time.time()
    for ep in range(args.epochs):
        for bidx in batches():
            ta = tok(texts[ga[bidx]].tolist(), padding=True, truncation=True,
                     max_length=args.max_len, return_tensors="pt")
            tb = tok(texts[gb[bidx]].tolist(), padding=True, truncation=True,
                     max_length=args.max_len, return_tensors="pt")
            ea = model(ta["input_ids"].cuda(), ta["attention_mask"].cuda())
            eb = model(tb["input_ids"].cuda(), tb["attention_mask"].cuda())
            sim = ea @ eb.T / args.tau
            lab = torch.arange(len(bidx), device=sim.device)
            loss = 0.5 * (ce(sim, lab) + ce(sim.T, lab))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(enc.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            if step % 50 == 0 or step == 1:
                acc = (sim.argmax(1) == lab).float().mean().item()
                el = time.time() - t0
                log(f"ep {ep} step {step}/{total} loss {loss.item():.4f} inbatch_acc {acc:.3f} "
                    f"eta {el / step * (total - step) / 60:.1f} min")
    out = wpath("biencoder")
    enc.m.save_pretrained(out)
    tok.save_pretrained(out)
    log(f"saved to {out}")


if __name__ == "__main__":
    main()
