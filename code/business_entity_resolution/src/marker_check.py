"""Distractor-marker words: how often does a finished output LINK records that carry them?

In train, look-alike distractors are built as: S1 name + an extra business word ("Holdings", "Group",
"Infratech", "Overseas", a location word like "Westgate"), same street, house number shifted a little.
Records with "holdings" are only 13% true copies in train. The French test records show the same
anatomy with French words (Participations, Développement, Holding, Groupe, ...) that never occur in
training, so the models may not recognise them. This prints, per country and word, the share of
S2/S3 records containing the word that the output links to some S1 (train: share that are true copies).

Usage: python marker_check.py OUT_DIR [OUT_DIR2 ...]      (folders relative to the project root)
"""
import argparse
import re
import unicodedata

import pandas as pd

import config

WORDS = ["holdings", "group", "infratech", "overseas", "westgate", "downtown", "services", "center",
         "participations", "developpement", "holding", "groupe", "distribution", "international", "associes"]


def load(split, k):
    d = pd.read_csv(config.DATA_DIR / split / f"{split}_source{k}.tsv", sep="\t", dtype=str, keep_default_na=False)
    d.columns = ["id", "name", "addr", "country"]
    return d


def norm(s):
    return unicodedata.normalize("NFKD", s.lower()).encode("ascii", "ignore").decode()


def main(outs):
    tr = pd.concat([load("train", 2), load("train", 3)], ignore_index=True)
    gt = pd.read_csv(config.DATA_DIR / "train" / "train_ground_truth.tsv", sep="\t", dtype=str, keep_default_na=False)
    true_t = set(i for x in gt.iloc[:, 1] for i in x.split(",") if i)
    te = pd.concat([load("test", 2), load("test", 3)], ignore_index=True)
    linked = {}
    for o in outs:
        m = pd.read_csv(config.PROJECT_ROOT / o / "matching_results.tsv", sep="\t", dtype=str, keep_default_na=False)
        linked[o] = set(i for x in m.iloc[:, 1] for i in x.split(",") if i)
    trn, ten = tr["name"].map(norm), te["name"].map(norm)
    tr_true = tr["id"].isin(true_t)
    base = {o: te["id"].isin(s) for o, s in linked.items()}
    print("all records: train true-copy share {:.3f} | test linked share: {}".format(
        tr_true.mean(), ", ".join(f"{o} {b.mean():.3f}" for o, b in base.items())))
    for w in WORDS:
        r = re.compile(rf"\b{w}\b")
        mt, me = trn.str.contains(r), ten.str.contains(r)
        line = f"{w:15s} train: {mt.sum():7,} recs, true {tr_true[mt].mean() if mt.any() else float('nan'):.3f} | test:"
        for cn in ("US", "India", "France"):
            mc = me & (te["country"] == cn)
            if mc.sum() < 200:
                continue
            line += f"  {cn} {mc.sum():,} recs linked " + "/".join(f"{base[o][mc].mean():.3f}" for o in outs)
        print(line, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("outs", nargs="+")
    main(ap.parse_args().outs)
