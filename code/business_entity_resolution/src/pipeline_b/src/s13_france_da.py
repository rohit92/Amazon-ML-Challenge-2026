"""Stage 13: France "noisy student" round for the cross-encoder, with data augmentation.

Ideas: Ditto (Li et al., VLDB 2021) augments entity-matching pairs so the model learns
"harder"; Noisy Student / uncertainty-aware self-training (PromptEM) note that confident
pseudo-labels alone add little. Our France pseudo-labels are the easy agreed pairs, so we add
France examples whose labels are correct BY CONSTRUCTION, built only from France test S1
records (after the department -> region fix of s12):

  synthetic positives  (S1, noisy copy of S1)        : typos, token deletion, name shuffle,
                                                         dropped region / number / legal form,
                                                         legal-form swap (SARL <-> SAS ...)
  synthetic ghosts     (S1, look-alike of S1) label 0: house number +-1..3 AND one business word
                                                         swapped for another France name word,
                                                         plus light noise (the look-alike pattern
                                                         seen among ownerless test records)
  pseudo-labels, France S1-S1 look-alike negatives, and US/India replay (as in s11)

Starts from BER_WORK/<--base> (default crossenc_fr from s11), trains 1 epoch at a low LR and
saves BER_WORK/crossenc_fr<tag>. Then run:
    python s12_france_fix.py --ce crossenc_fr<tag> --tag fx<tag>
Checks on held-out synthetic positives / ghosts / pseudo pairs / S1-S1 negatives and on
US/India validation pairs are printed for the base and the new model.
"""
import argparse
import json

import numpy as np
import pandas as pd

import s11_france_ce as s11
import s12_france_fix as s12
import s8_stage2 as s8
from common import LEGAL_SET, log, wpath
from s9_cross_encoder import score, texts

REGIONS = ("hauts de france", "nouvelle aquitaine", "pays de la loire")
FR_LEGAL = ["sarl", "sas", "sasu", "eurl", "sa", "sci", "ei"]


def _typo(tok, rng):
    if len(tok) < 4:
        return tok
    i = int(rng.integers(0, len(tok) - 1))
    op = rng.integers(0, 4)
    if op == 0:
        return tok[:i] + tok[i + 1] + tok[i] + tok[i + 2:]
    if op == 1:
        return tok[:i] + tok[i + 1:]
    if op == 2:
        return tok[:i] + tok[i] + tok[i:]
    return tok[:i] + "aeiourstn"[int(rng.integers(0, 9))] + tok[i + 1:]


def noisy_copy(text, rng, n_ops=None, ops=None):
    """Label-preserving noise on a normalised 'name | address' text."""
    name, _, addr = text.partition(" | ")
    nt, at = name.split(), addr.split()
    ops = ops or ["typo_n", "typo_a", "del_n", "del_a", "shuffle", "region", "num", "legal"]
    k = n_ops or int(rng.integers(1, 4))
    for op in rng.choice(ops, size=k, replace=False):
        if op == "typo_n" and nt:
            j = int(rng.integers(0, len(nt)))
            nt[j] = _typo(nt[j], rng)
        elif op == "typo_a" and at:
            j = int(rng.integers(0, len(at)))
            if not at[j].isdigit():
                at[j] = _typo(at[j], rng)
        elif op == "del_n" and sum(t not in LEGAL_SET for t in nt) > 2:
            del nt[int(rng.integers(0, len(nt)))]
        elif op == "del_a" and len(at) > 3:
            del at[int(rng.integers(0, len(at)))]
        elif op == "shuffle" and len(nt) > 1:
            rng.shuffle(nt)
        elif op == "region":
            s_ = " ".join(at)
            for r in REGIONS:
                s_ = s_.replace(r, " ")
            at = s_.split() or at
        elif op == "num" and any(t.isdigit() for t in at) and rng.random() < 0.5:
            at = [t for t in at if not t.isdigit()] or at
        elif op == "legal":
            leg = [j for j, t in enumerate(nt) if t in LEGAL_SET]
            if leg and rng.random() < 0.5:
                del nt[leg[0]]
            elif leg:
                nt[leg[0]] = FR_LEGAL[int(rng.integers(0, len(FR_LEGAL)))]
            else:
                nt.append(FR_LEGAL[int(rng.integers(0, len(FR_LEGAL)))])
    return " ".join(nt) + " | " + " ".join(at)


def ghost(text, rng, vocab):
    """Look-alike of another business: nearby house number + one business word swapped."""
    name, _, addr = text.partition(" | ")
    nt, at = name.split(), addr.split()
    num = [j for j, t in enumerate(at) if t.isdigit()]
    words = [j for j, t in enumerate(nt) if t not in LEGAL_SET and len(t) >= 3]
    if not num or not words:
        return None
    j = num[0]
    v = int(at[j]) + int(rng.choice([-3, -2, -1, 1, 2, 3]))
    at[j] = str(max(1, v)) if v != int(at[j]) else str(int(at[j]) + 1)
    w = words[int(rng.integers(0, len(words)))]
    new = vocab[int(rng.integers(0, len(vocab)))]
    nt[w] = new if new != nt[w] else vocab[int(rng.integers(0, len(vocab)))]
    out = " ".join(nt) + " | " + " ".join(at)
    return noisy_copy(out, rng, n_ops=1, ops=["typo_n", "typo_a", "shuffle", "legal"]) \
        if rng.random() < 0.5 else out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pseudo", default="pseudo_fr_ids.tsv.gz")
    ap.add_argument("--base", default="crossenc_fr", help="starting cross-encoder in BER_WORK")
    ap.add_argument("--tag", default="3")
    ap.add_argument("--n-syn", type=int, default=200_000, help="synthetic positives and ghosts each")
    ap.add_argument("--n-s1neg", type=int, default=100_000)
    ap.add_argument("--n-orig", type=int, default=150_000)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--freeze-layers", type=int, default=2)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--infer-batch", type=int, default=2048)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--country", default="France")
    args = ap.parse_args()
    import torch
    rng = np.random.default_rng(3)

    trecs = pd.read_pickle(wpath("test_recs.pkl"))
    s12.renormalize_country(trecs, args.country)
    fr1 = np.where((trecs.src.values == 1) & (trecs.country.astype(str).values == args.country))[0]
    t_fr1 = texts(trecs, fr1)

    # vocabulary of France business words (frequent non-legal core-name tokens)
    cnt = pd.Series(" ".join(trecs.name_core.values[fr1]).split()).value_counts()
    vocab = [w for w, c in cnt.items() if c >= 20 and len(w) >= 3 and w not in LEGAL_SET][:3000]
    log(f"{args.country} S1 records {len(fr1):,} | business-word vocabulary {len(vocab):,}")

    # synthetic positives and ghosts
    pi = rng.choice(len(fr1), min(args.n_syn, len(fr1)), replace=True)
    syn_a = t_fr1[pi]
    syn_p = np.array([noisy_copy(t, rng) for t in syn_a], dtype=object)
    gi = rng.choice(len(fr1), min(2 * args.n_syn, 2 * len(fr1)), replace=True)
    g = [(t_fr1[i], ghost(t_fr1[i], rng, vocab)) for i in gi]
    g = [(x, y) for x, y in g if y is not None][:args.n_syn]
    gh_a = np.array([x for x, _ in g], dtype=object)
    gh_b = np.array([y for _, y in g], dtype=object)
    for x, y in list(zip(syn_a, syn_p))[:3]:
        log(f"  POS  {x}  <->  {y}")
    for x, y in list(zip(gh_a, gh_b))[:3]:
        log(f"  GHOST {x}  <->  {y}")
    hp, hg = rng.random(len(syn_a)) < 0.03, rng.random(len(gh_a)) < 0.03

    # pseudo-labels and S1-S1 negatives (texts from the re-normalised records)
    idx = pd.Index(trecs.entity_id.values)
    ps = s11.read_pseudo(args.pseudo)
    pa, pb = idx.get_indexer(ps.s1_id.values), idx.get_indexer(ps.t_id.values)
    ok = (pa >= 0) & (pb >= 0)
    pa, pb, py = pa[ok], pb[ok], ps.y.values[ok]
    hold = np.isin(pa, rng.choice(np.unique(pa), max(1, len(np.unique(pa)) // 20), replace=False))
    ta_p, tb_p = texts(trecs, pa), texts(trecs, pb)
    na, nb = s11.s1_negatives(trecs, args.country, args.n_s1neg, rng)
    nh = rng.random(len(na)) < 0.05
    ta_n, tb_n = texts(trecs, na), texts(trecs, nb)

    # US/India replay
    recs = pd.read_pickle(wpath("train_recs.pkl"))
    d = np.load(wpath("train_pairs.npz"))
    names = json.load(open(wpath("feature_names.json")))
    X = np.load(wpath("train_X.npy"), mmap_mode="r")
    tr = np.where(~d["is_val"].astype(bool))[0]
    y = d["y"][tr]
    cos = np.asarray(X[tr, names.index("cos")], np.float32)
    pos = rng.choice(tr[y == 1], args.n_orig, replace=False)
    neg = rng.choice(tr[y == 0][np.argsort(-cos[y == 0])[:4 * args.n_orig]], args.n_orig, replace=False)
    sel = np.concatenate([pos, neg])
    ta_o, tb_o, lab_o = texts(recs, d["a"][sel]), texts(recs, d["b"][sel]), d["y"][sel].astype(np.float32)
    del recs, X

    ta = np.concatenate([syn_a[~hp], gh_a[~hg], ta_p[~hold], ta_n[~nh], ta_o])
    tb = np.concatenate([syn_p[~hp], gh_b[~hg], tb_p[~hold], tb_n[~nh], tb_o])
    lab = np.concatenate([np.ones((~hp).sum()), np.zeros((~hg).sum()), py[~hold],
                          np.zeros((~nh).sum()), lab_o]).astype(np.float32)
    sw = rng.random(len(lab)) < 0.5            # random order swap (Ditto entry swap)
    ta, tb = np.where(sw, tb, ta), np.where(sw, ta, tb)
    log(f"training mix: synthetic pos {(~hp).sum():,} + ghosts {(~hg).sum():,} + pseudo "
        f"{(~hold).sum():,} + S1-S1 neg {(~nh).sum():,} + replay {len(sel):,} = {len(lab):,}")
    s11.finetune(ta, tb, lab, args, torch)

    # checks: base vs new
    a, b, yv, X1, p1, R = s8.val_stage1()
    del X1
    samp = np.sort(rng.choice(len(R), min(100_000, len(R)), replace=False))
    recs = pd.read_pickle(wpath("train_recs.pkl"))
    va, vb, vy = texts(recs, a[R][samp]), texts(recs, b[R][samp]), yv[R][samp]
    del recs
    for nm, path in (("base", args.base), ("new", f"crossenc_fr{args.tag}")):
        m, tk = s11.load_scorer(wpath(path), torch)
        c1 = score(m, tk, syn_a[hp], syn_p[hp], args, torch)
        c2 = score(m, tk, gh_a[hg], gh_b[hg], args, torch)
        c3 = score(m, tk, ta_p[hold], tb_p[hold], args, torch)
        c4 = score(m, tk, ta_n[nh], tb_n[nh], args, torch)
        c5 = score(m, tk, va, vb, args, torch)
        log(f"CHECK {nm:4s}: synthetic pos recall {(c1 >= .5).mean():.4f} | ghosts wrongly>=.5 "
            f"{(c2 >= .5).mean():.4f} | pseudo acc {((c3 >= .5) == py[hold]).mean():.4f} | "
            f"S1-S1 wrongly>=.5 {(c4 >= .5).mean():.4f} | US/India acc {((c5 >= .5) == vy).mean():.4f}")
        del m
        torch.cuda.empty_cache()
    log(f"next: python s12_france_fix.py --ce crossenc_fr{args.tag} --tag fx{args.tag}")


if __name__ == "__main__":
    main()
