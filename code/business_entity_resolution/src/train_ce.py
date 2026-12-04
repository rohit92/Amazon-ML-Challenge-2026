"""Step 5c (GPU): fine-tune a multilingual cross-encoder on (S1 record, S2/S3 record) pairs.

Model: intfloat/multilingual-e5-small (MIT license, 118M parameters; XLM-R tokenizer, so Indic
scripts and French are covered), loaded from the local Hugging Face cache — no download needed.
It reads the RAW name + address of both records, so it can learn character-level patterns that
hand-made features miss (typo vs deliberately changed look-alike, transliteration, DBA names).

Training pairs come only from stage-1 training S1 entities (part 0); parts 1 and 3 (stage-2
train / eval) and the test set are never seen, so the score is an honest stage-2 feature.

Usage: python train_ce.py [--smoke] [--n-pos 1500000] [--n-neg 1500000] [--epochs 1] [--hard-k 8]
       python train_ce.py --init ce_model --pseudo pseudo_fr.parquet --out ce_model_fr ...
         (continue from a trained cross-encoder, mixing in pseudo-labelled pairs, see france_pseudo.py)
"""
import argparse
import json
import math
import os
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
# Variable-length batches otherwise leave the CUDA caching allocator holding many GB it never reuses.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

import config
from blocking import load_split
from evaluate import load_ground_truth_pairs
from train import label_pairs, split_parts

MODEL_NAME = "intfloat/multilingual-e5-small"
CE_DIR = config.WORK_DIR / "ce_model"
MAX_LEN = 128


def record_text(name: str, addr: str, fmt: str = "plain") -> str:
    """plain: "name | address"; ditto: attribute-tagged serialization (Li et al., Ditto, VLDB 2020)."""
    if fmt == "ditto":
        return f"[COL] name [VAL] {name} [COL] address [VAL] {addr}"
    return f"{name} | {addr}" if addr else name


def model_format(path) -> str:
    """Text format a trained cross-encoder folder expects (ce_format.json, written by train_ce.py)."""
    f = path / "ce_format.json"
    return json.loads(f.read_text())["format"] if f.exists() else "plain"


class PairData(Dataset):
    def __init__(self, a, b, y):
        self.a, self.b, self.y = a, b, y

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.a[i], self.b[i], self.y[i]


def make_collate(tok):
    def collate(batch):
        a, b, y = zip(*batch)
        enc = tok(list(a), list(b), truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt")
        enc["labels"] = torch.tensor(y, dtype=torch.float32)
        return enc
    return collate


def training_pairs(train_frac, valid_frac, n_pos, n_neg, seed=config.SEED, hard_k=8, s1_range=None, fmt="plain"):
    """All-positive + hard-negative sample from part-0 S1 entities, or, with s1_range=(lo, hi), from the
    S1 rows whose split draw u lies in [lo, hi) (e.g. (0.6, 1.0): S1s used by no other model; parts
    1 and 3, u in [0.4, 0.6), stay unseen either way)."""
    s1, t = load_split("train", ["id", "name", "addr"])
    c = pd.read_parquet(config.WORK_DIR / "train_cands.parquet", columns=["s1", "t", "cos_comb"])
    part = split_parts(len(s1), train_frac, valid_frac)
    if s1_range:
        u = np.random.default_rng(config.SEED).random(len(s1))
        lo = train_frac + valid_frac + 0.1
        assert s1_range[0] >= lo or s1_range[1] <= train_frac, "s1_range overlaps the stage-2 parts 1 / 3"
        use = (u >= s1_range[0]) & (u < s1_range[1]) & (part != 1)
    else:
        use = part == 0
    c = c[use[c["s1"].to_numpy()]].reset_index(drop=True)
    c["y"] = label_pairs(c, s1, t, load_ground_truth_pairs())
    rng = np.random.default_rng(seed)
    pos = c[c["y"] == 1]
    neg = c[c["y"] == 0]
    # hard negatives = the most similar wrong candidates of each S1 (what the model must reject)
    neg = neg.assign(r=neg.groupby("s1")["cos_comb"].rank(ascending=False, method="first"))
    hard, easy = neg[neg["r"] <= hard_k], neg[neg["r"] > hard_k]
    pos = pos.sample(min(n_pos, len(pos)), random_state=seed)
    n_hard = min(int(n_neg * 0.8), len(hard))
    neg = pd.concat([hard.sample(n_hard, random_state=seed),
                     easy.sample(min(n_neg - n_hard, len(easy)), random_state=seed)])
    d = pd.concat([pos, neg])[["s1", "t", "y"]].sample(frac=1.0, random_state=seed).reset_index(drop=True)
    a = [record_text(n, ad, fmt) for n, ad in zip(s1["name"].to_numpy()[d["s1"]], s1["addr"].to_numpy()[d["s1"]])]
    b = [record_text(n, ad, fmt) for n, ad in zip(t["name"].to_numpy()[d["t"]], t["addr"].to_numpy()[d["t"]])]
    return a, b, d["y"].to_numpy(np.float32), d["s1"].to_numpy()


def main(args):
    t0 = time.time()
    torch.manual_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_pos, n_neg = (3000, 3000) if args.smoke else (args.n_pos, args.n_neg)
    s1_range = tuple(float(x) for x in args.s1_range.split(",")) if args.s1_range else None
    a, b, y, grp = training_pairs(args.train_frac, args.valid_frac, n_pos, n_neg, seed=args.seed, hard_k=args.hard_k,
                                  s1_range=s1_range, fmt=args.format)
    hold = (grp % 50) == 0                          # ~2% of S1 entities for a quick held-out check
    if args.pseudo:
        ps = pd.read_parquet(config.WORK_DIR / args.pseudo)
        a, b = a + ps["a"].tolist(), b + ps["b"].tolist()
        y = np.concatenate([y, ps["y"].to_numpy(np.float32)])
        hold = np.concatenate([hold, np.zeros(len(ps), dtype=bool)])
        print(f"+ {len(ps):,} pseudo-labelled pairs from {args.pseudo} (pos {ps['y'].mean():.1%})", flush=True)
    print(f"pairs: {len(y):,} (pos {y.mean():.1%}), held-out {hold.sum():,} ({time.time() - t0:.0f}s) on {dev}",
          flush=True)

    src = str(config.WORK_DIR / args.init) if args.init else MODEL_NAME
    tok = AutoTokenizer.from_pretrained(src)
    model = AutoModelForSequenceClassification.from_pretrained(src, num_labels=1).to(dev)
    tr_idx, ho_idx = np.flatnonzero(~hold), np.flatnonzero(hold)
    collate = make_collate(tok)
    dl = DataLoader(PairData([a[i] for i in tr_idx], [b[i] for i in tr_idx], y[tr_idx]), batch_size=args.batch,
                    shuffle=True, num_workers=6, collate_fn=collate, drop_last=True)
    dl_ho = DataLoader(PairData([a[i] for i in ho_idx], [b[i] for i in ho_idx], y[ho_idx]), batch_size=512,
                       shuffle=False, num_workers=6, collate_fn=collate)
    steps = args.epochs * len(dl)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.05 * steps), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    loss_fn = torch.nn.BCEWithLogitsLoss()

    def held_out():
        model.eval()
        losses, correct, n = [], 0, 0
        with torch.no_grad():
            for enc in dl_ho:
                lab = enc.pop("labels").to(dev)
                with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                    logit = model(**{k: v.to(dev) for k, v in enc.items()}).logits.squeeze(-1).float()
                losses.append(loss_fn(logit, lab).item() * len(lab))
                correct += ((logit > 0).float() == lab).sum().item()
                n += len(lab)
        model.train()
        return sum(losses) / max(n, 1), correct / max(n, 1)

    model.train()
    step = 0
    for ep in range(args.epochs):
        for enc in dl:
            lab = enc.pop("labels").to(dev)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                logit = model(**{k: v.to(dev) for k, v in enc.items()}).logits.squeeze(-1)
            loss = loss_fn(logit.float(), lab)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            if step % 500 == 0 or step == steps:
                rate = step * args.batch / (time.time() - t0)
                print(f"  epoch {ep} step {step}/{steps} loss {loss.item():.4f} (~{rate:.0f} pairs/s overall)", flush=True)
            if step % 5000 == 0:
                print(f"  held-out logloss/acc: {held_out()}", flush=True)
    ho = held_out()
    print(f"final held-out logloss {ho[0]:.4f}, accuracy {ho[1]:.4f} ({time.time() - t0:.0f}s)", flush=True)
    if not args.smoke:
        out = config.WORK_DIR / args.out
        out.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(out)
        tok.save_pretrained(out)
        (out / "ce_format.json").write_text(json.dumps({"format": args.format}))
        print(f"saved to {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="tiny run to check the setup; saves nothing")
    ap.add_argument("--train-frac", type=float, default=0.4)
    ap.add_argument("--valid-frac", type=float, default=0.1)
    ap.add_argument("--n-pos", type=int, default=1_500_000)
    ap.add_argument("--n-neg", type=int, default=1_500_000)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--hard-k", type=int, default=8, help="negatives ranked <= K by cos_comb count as hard")
    ap.add_argument("--init", default=None, help="continue from this model folder (inside WORK_DIR)")
    ap.add_argument("--pseudo", default=None, help="parquet (inside WORK_DIR) with extra pairs: a, b, y")
    ap.add_argument("--out", default="ce_model", help="output folder inside WORK_DIR")
    ap.add_argument("--s1-range", default=None, help="train on S1 rows with split draw u in [lo,hi), e.g. 0.6,1.0")
    ap.add_argument("--format", default="plain", choices=["plain", "ditto"], help="record text serialization")
    ap.add_argument("--seed", type=int, default=config.SEED)
    main(ap.parse_args())
