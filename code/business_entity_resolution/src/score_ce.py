"""Step 5d (GPU): score the pairs that stage 1 is not sure about with the fine-tuned cross-encoder.

Selection (same rule everywhere): per S1, its top TOP_K candidates by stage-1 probability that
have p >= P_FLOOR, plus any pair with p >= P_ANY. Everything else (clear non-matches) keeps
NaN, which LightGBM treats as missing.

Writes one float32 array per set, aligned with that set's rows:
    ce_part1.npy  -> valid_preds.parquet   (stage-2 training S1s)
    ce_part3.npy  -> part3_preds.parquet   (stage-2 evaluation S1s)
    ce_test.npy   -> test_cands.parquet    (+ test_probs.npy)

Usage: python score_ce.py [--sets part1,part3,test]
       python score_ce.py --model ce_model_fr --sets test --country France --suffix _fr
         (score only one country's test pairs with another model -> ce_test_fr.npy, NaN elsewhere)
"""
import argparse
import os
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
# Variable-length batches otherwise leave the CUDA caching allocator holding many GB it never reuses.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

import config
from blocking import load_split
from prune import select
from train_ce import CE_DIR, MAX_LEN, model_format, record_text


@torch.no_grad()
def score_texts(model, tok, a, b, dev, batch=1024) -> np.ndarray:
    """Sigmoid scores; pairs are length-sorted so padding (and time) stays small."""
    order = np.argsort([len(x) + len(y) for x, y in zip(a, b)])
    out = np.empty(len(a), dtype=np.float32)
    t0 = time.time()
    for k, s in enumerate(range(0, len(order), batch)):
        idx = order[s:s + batch]
        enc = tok([a[i] for i in idx], [b[i] for i in idx], truncation=True, max_length=MAX_LEN,
                  padding=True, return_tensors="pt").to(dev)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            logit = model(**enc).logits.squeeze(-1).float()
        out[idx] = torch.sigmoid(logit).cpu().numpy()
        if k % 2000 == 0:
            print(f"    {s + len(idx):,}/{len(a):,} ({time.time() - t0:.0f}s)", flush=True)
    return out


def score_set(name, s1_idx, t_idx, p, s1rec, trec, model, tok, dev, country=None, suffix="", fmt="plain",
              skip_country=None):
    m = select(s1_idx, p)
    if country:
        m &= s1rec["country"].astype(str).to_numpy()[s1_idx] == country
    if skip_country:
        m &= s1rec["country"].astype(str).to_numpy()[s1_idx] != skip_country
    a = [record_text(n, ad, fmt) for n, ad in zip(s1rec["name"].to_numpy()[s1_idx[m]], s1rec["addr"].to_numpy()[s1_idx[m]])]
    b = [record_text(n, ad, fmt) for n, ad in zip(trec["name"].to_numpy()[t_idx[m]], trec["addr"].to_numpy()[t_idx[m]])]
    print(f"  {name}: scoring {m.sum():,} of {len(m):,} pairs", flush=True)
    ce = np.full(len(m), np.nan, dtype=np.float32)
    ce[m] = score_texts(model, tok, a, b, dev)
    np.save(config.WORK_DIR / f"ce_{name}{suffix}.npy", ce)


def main(sets, model_dir="ce_model", country=None, suffix="", skip_country=None):
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    path = config.WORK_DIR / model_dir
    fmt = model_format(path)
    print(f"model {model_dir}, text format {fmt}", flush=True)
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path).to(dev).eval()
    if {"part1", "part3"} & set(sets):
        s1, t = load_split("train", ["id", "name", "addr"])
        for name, path in (("part1", "valid_preds.parquet"), ("part3", "part3_preds.parquet")):
            if name in sets:
                d = pd.read_parquet(config.WORK_DIR / path, columns=["s1", "t", "p"])
                score_set(name, d["s1"].to_numpy(), d["t"].to_numpy(), d["p"].to_numpy(), s1, t, model, tok, dev,
                          suffix=suffix, fmt=fmt)
    if "test" in sets:
        s1, t = load_split("test", ["id", "name", "addr", "country"])
        c = pd.read_parquet(config.WORK_DIR / "test_cands.parquet", columns=["s1", "t"])
        p = np.load(config.WORK_DIR / "test_probs.npy")
        score_set("test", c["s1"].to_numpy(), c["t"].to_numpy(), p, s1, t, model, tok, dev, country, suffix, fmt,
                  skip_country)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="part1,part3,test")
    ap.add_argument("--model", default="ce_model", help="cross-encoder folder inside WORK_DIR")
    ap.add_argument("--country", default=None, help="test only: score just this country's pairs")
    ap.add_argument("--suffix", default="", help="output name suffix, e.g. _fr -> ce_test_fr.npy")
    ap.add_argument("--skip-country", default=None, help="test only: leave this country's pairs unscored (NaN)")
    a = ap.parse_args()
    main(a.sets.split(","), a.model, a.country, a.suffix, a.skip_country)
