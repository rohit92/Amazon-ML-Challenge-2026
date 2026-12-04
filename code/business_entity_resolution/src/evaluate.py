"""Local scoring: macro F0.5 per Source-1 entity, exactly as described in the problem statement."""
import numpy as np
import pandas as pd

import config


def load_ground_truth_pairs() -> pd.DataFrame:
    """Train ground truth as a long table (s1_id, t_id); singletons are absent from it."""
    gt = pd.read_csv(config.DATA_DIR / "train" / "train_ground_truth.tsv", sep="\t", dtype=str,
                     keep_default_na=False)
    gt.columns = ["s1_id", "ids"]
    gt = gt[gt["ids"] != ""]
    gt = gt.assign(t_id=gt["ids"].str.split(",")).explode("t_id")[["s1_id", "t_id"]]
    return gt.reset_index(drop=True)


def macro_f05(pred_pairs: pd.DataFrame, gt_pairs: pd.DataFrame, s1_ids) -> float:
    """Macro-averaged F0.5 over `s1_ids`.

    pred_pairs / gt_pairs: DataFrames with columns s1_id, t_id (one row per predicted / true link).
    Entities with no true matches score 1.0 for an empty prediction and 0.0 otherwise.
    """
    s1_ids = pd.Index(pd.unique(np.asarray(s1_ids)))
    pred = pred_pairs[pred_pairs["s1_id"].isin(s1_ids)]
    gt = gt_pairs[gt_pairs["s1_id"].isin(s1_ids)]
    n_pred = pred.groupby("s1_id").size().reindex(s1_ids, fill_value=0).to_numpy(float)
    n_true = gt.groupby("s1_id").size().reindex(s1_ids, fill_value=0).to_numpy(float)
    tp = pred.merge(gt, on=["s1_id", "t_id"]).groupby("s1_id").size().reindex(s1_ids, fill_value=0).to_numpy(float)

    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where(n_pred > 0, tp / n_pred, 0.0)
        r = np.where(n_true > 0, tp / n_true, 0.0)
        f = np.where(tp > 0, 1.25 * p * r / (0.25 * p + r), 0.0)
    f = np.where(n_true == 0, (n_pred == 0).astype(float), f)
    return float(f.mean())


def blocking_report(cand_pairs: pd.DataFrame, gt_pairs: pd.DataFrame, s1_ids) -> dict:
    """Recall ceiling of a candidate set: share of true links it contains, plus its size."""
    s1_ids = pd.Index(pd.unique(np.asarray(s1_ids)))
    gt = gt_pairs[gt_pairs["s1_id"].isin(s1_ids)]
    cand = cand_pairs[cand_pairs["s1_id"].isin(s1_ids)]
    hit = gt.merge(cand[["s1_id", "t_id"]].drop_duplicates(), on=["s1_id", "t_id"])
    return {
        "pair_recall": len(hit) / max(len(gt), 1),
        "cands_per_s1": len(cand) / max(len(s1_ids), 1),
        "n_cand_pairs": len(cand),
    }
