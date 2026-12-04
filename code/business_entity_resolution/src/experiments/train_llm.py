"""LLM reranker: fine-tune a Qwen3 model (Apache-2.0, multilingual) as a pair classifier (GPU).

The small cross-encoders score every candidate; this larger model is only used afterwards, on
the pairs the ensemble is unsure about (see llm_rerank.py), so its cost stays manageable.
Input is one prompt per pair; the classification head reads the last token.

  full fine-tuning (default, Qwen3-0.6B): fp32 weights, fp16 autocast
  --lora R (e.g. Qwen3-4B): frozen fp16 base + trainable LoRA adapters of rank R (needs peft),
                            gradient checkpointing; the adapter folder is what gets saved
In both cases embeddings and RMSNorms are kept in fp32 so the residual stream stays fp32
(the Quadro RTX 6000 has no bf16, and Qwen activations can leave the fp16 range).

Training data: hard pairs of stage-1 training S1 entities (part 0: all true links + the most
similar wrong candidates), optionally extra labelled pairs (France pseudo-labels, S1-S1 look-alike
negatives) from --extra parquet files with columns a, b, y.

Usage: python train_llm.py [--n-pos 150000] [--n-neg 150000] [--extra pseudo_fr_r2.parquet] [--out llm_model]
       python train_llm.py --base Qwen/Qwen3-4B --lora 16 --batch 16 --lr 1e-4 --out llm_model_4b ...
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
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

import config
from train_ce import PairData, training_pairs

LLM_NAME = "Qwen/Qwen3-0.6B"
MAX_LEN = 160
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def prompt(a: str, b: str) -> str:
    return f"Business record A: {a}\nBusiness record B: {b}\nAre A and B the same real-world business?"


def fp32_norms(model):
    """Embeddings + RMSNorms in fp32, so the residual stream stays fp32 under fp16 autocast."""
    for mod in model.modules():
        if isinstance(mod, torch.nn.Embedding) or "norm" in type(mod).__name__.lower():
            mod.float()
    return model


def load_llm(path, dev, dtype=torch.float32):
    tok = AutoTokenizer.from_pretrained(path)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForSequenceClassification.from_pretrained(path, num_labels=1, torch_dtype=dtype)
    model.config.pad_token_id = tok.pad_token_id
    return tok, fp32_norms(model).to(dev)


def load_for_inference(path, dev="cuda"):
    """Fine-tuned folder (full model, or LoRA adapter on top of its base) -> tokenizer, eval model.
    Use it under torch.autocast('cuda', dtype=torch.float16), like in training."""
    adapter = path / "adapter_config.json"
    if adapter.exists():
        from peft import PeftModel
        base = json.loads(adapter.read_text())["base_model_name_or_path"]
        tok, model = load_llm(base, dev, torch.float16)
        model = PeftModel.from_pretrained(model, path).merge_and_unload()
        model = fp32_norms(model)
    else:
        tok, model = load_llm(path, dev)
    return tok, model.eval()


def make_collate(tok):
    def collate(batch):
        a, b, y = zip(*batch)
        enc = tok([prompt(x, z) for x, z in zip(a, b)], truncation=True, max_length=MAX_LEN, padding=True,
                  return_tensors="pt")
        enc["labels"] = torch.tensor(y, dtype=torch.float32)
        return enc
    return collate


def main(args):
    t0 = time.time()
    torch.manual_seed(config.SEED)
    dev = torch.device("cuda")
    a, b, y, grp = training_pairs(args.train_frac, args.valid_frac, args.n_pos, args.n_neg, hard_k=args.hard_k)
    for f in args.extra or []:
        ex = pd.read_parquet(config.WORK_DIR / f)
        if args.extra_n and len(ex) > args.extra_n:
            ex = ex.sample(args.extra_n, random_state=config.SEED)
        a, b = a + ex["a"].tolist(), b + ex["b"].tolist()
        y = np.concatenate([y, ex["y"].to_numpy(np.float32)])
        print(f"+ {len(ex):,} pairs from {f} (pos {ex['y'].mean():.1%})", flush=True)
    print(f"training pairs {len(y):,} (pos {y.mean():.1%}) ({time.time() - t0:.0f}s)", flush=True)

    if args.lora:
        from peft import LoraConfig, get_peft_model
        tok, model = load_llm(args.base, dev, torch.float16)
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model = get_peft_model(model, LoraConfig(task_type="SEQ_CLS", r=args.lora, lora_alpha=2 * args.lora,
                                                 lora_dropout=0.05, target_modules=LORA_TARGETS,
                                                 modules_to_save=["score"]))
        for prm in model.parameters():          # trainable weights in fp32 (GradScaler needs that)
            if prm.requires_grad:
                prm.data = prm.data.float()
        model.print_trainable_parameters()
    else:
        tok, model = load_llm(args.base, dev)
    dl = DataLoader(PairData(a, b, y), batch_size=args.batch, shuffle=True, num_workers=6,
                    collate_fn=make_collate(tok), drop_last=True)
    steps = len(dl)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.03 * steps), steps)
    scaler = torch.amp.GradScaler("cuda")
    loss_fn = torch.nn.BCEWithLogitsLoss()
    model.train()
    run_loss, n_bad = [], 0
    for step, enc in enumerate(dl, 1):
        lab = enc.pop("labels").to(dev)
        with torch.autocast("cuda", dtype=torch.float16):
            logit = model(**{k: v.to(dev) for k, v in enc.items()}).logits.squeeze(-1)
        loss = loss_fn(logit.float(), lab)
        if not torch.isfinite(loss):
            n_bad += 1                                  # fp16 overflow in the forward pass: skip batch
            opt.zero_grad(set_to_none=True)
            continue
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        run_loss.append(loss.item())
        if step % 200 == 0 or step == steps:
            el = time.time() - t0
            print(f"  step {step}/{steps} loss(avg200) {np.mean(run_loss[-200:]):.4f} non-finite {n_bad} "
                  f"({step * args.batch / max(el, 1):.0f} pairs/s overall, {el / 60:.0f} min, "
                  f"ETA {(steps - step) * el / step / 60:.0f} min)", flush=True)
    out = config.WORK_DIR / args.out
    out.mkdir(parents=True, exist_ok=True)
    if args.lora:
        model.save_pretrained(out)
    else:
        model.half().save_pretrained(out)
    tok.save_pretrained(out)
    print(f"saved {out}, non-finite batches skipped: {n_bad} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=LLM_NAME)
    ap.add_argument("--lora", type=int, default=0, help="LoRA rank (0 = full fine-tuning)")
    ap.add_argument("--train-frac", type=float, default=0.4)
    ap.add_argument("--valid-frac", type=float, default=0.1)
    ap.add_argument("--n-pos", type=int, default=150_000)
    ap.add_argument("--n-neg", type=int, default=150_000)
    ap.add_argument("--hard-k", type=int, default=6, help="negatives among the S1's K most similar candidates")
    ap.add_argument("--extra", nargs="*", default=None, help="extra labelled parquet files (a, b, y) in WORK_DIR")
    ap.add_argument("--extra-n", type=int, default=100_000, help="max rows taken from each extra file")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--out", default="llm_model")
    main(ap.parse_args())
