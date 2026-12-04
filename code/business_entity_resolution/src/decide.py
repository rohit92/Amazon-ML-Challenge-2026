"""Step 5: turn pair probabilities into final match lists, and tune that decision rule.

Decision rule (all parameters tuned for macro F0.5 on held-out S1 entities):
1. Exclusive assignment: an S2/S3 record may belong to at most one S1 (true for 100% of the
   training labels), so each record is kept only for the S1 that gives it the highest probability.
2. thr   : keep surviving pairs with probability >= thr.
3. t_min : an S1 left with nothing >= thr still gets its single best pair if p >= t_min — an
           empty list scores 0 unless the entity really is a singleton (5.6% of S1).
4. alpha : drop pairs whose p < alpha * (best p of the same S1) — a relative cut.

Alternative rule "efm" (expected F-measure maximization, the decision-theoretic approach of
Ye et al., ICML 2012 / Dembczynski et al., NIPS 2011): after exclusive assignment, treat each
S1's candidates as independent Bernoulli(p) and predict the top-k set with the highest EXPECTED
F0.5 (k = 0 means "singleton"). This is optimal for an instance-wise F-measure such as ours when
p is calibrated; a temperature on the logits and an expected number of links the blocking
missed ("miss") are tuned on held-out S1 entities.
"""
import numpy as np
import pandas as pd

from features import group_rank

NO_T_MIN = 1.01   # t_min value that disables rule 3


def exclusive_best(s1: np.ndarray, t: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Boolean mask: True where the pair is the highest-probability S1 for its target record."""
    order = np.lexsort((-p, t))
    first = np.r_[True, t[order][1:] != t[order][:-1]]
    keep = np.zeros(len(t), dtype=bool)
    keep[order[first]] = True
    return keep


def _prepare(s1, t, p, exclusive: bool):
    """Pieces of the rule that do not depend on thr / t_min / alpha."""
    ok = exclusive_best(s1, t, p) if exclusive else np.ones(len(p), dtype=bool)
    pe = np.where(ok, p, -1.0).astype(np.float32)
    rank, gap, _ = group_rank(s1, pe)
    best = pe + gap                    # best surviving probability of the pair's S1
    return ok, ok & (rank == 0), best


def _apply(p, ok, is_top, best, thr, t_min, alpha):
    keep = (ok & (p >= thr)) | (is_top & (p >= t_min))
    if alpha > 0:
        keep &= p >= alpha * best
    return keep


def decide(s1: np.ndarray, t: np.ndarray, p: np.ndarray, thr: float, exclusive: bool = True,
           t_min: float = NO_T_MIN, alpha: float = 0.0) -> np.ndarray:
    """Mask of predicted links."""
    ok, is_top, best = _prepare(s1, t, p, exclusive)
    return _apply(p, ok, is_top, best, thr, t_min, alpha)


EFM_MAX_K = 12


def _f05_table(m: int) -> np.ndarray:
    """F0.5 for k predicted, a of them correct, b true links not predicted: table[k, a, b]."""
    tab = np.zeros((m + 1, m + 1, m + 2))
    for k in range(m + 1):
        for a in range(k + 1):
            for b in range(m + 2):
                if a == 0:
                    tab[k, a, b] = 1.0 if (k == 0 and b == 0) else 0.0
                else:
                    tab[k, a, b] = 1.25 * a / (1.25 * a + 0.25 * b + (k - a))
    return tab


def _efm_best_k(P: np.ndarray, miss: float, chunk: int = 100_000) -> np.ndarray:
    """P: [groups, M] candidate probabilities sorted descending. Returns the best k per group."""
    n, m = P.shape
    tab = _f05_table(m)
    best = np.empty(n, dtype=np.int32)
    for s in range(0, n, chunk):
        p = P[s:s + chunk]
        c = len(p)
        pre = np.zeros((c, m + 1, m + 1))           # pre[:, k, a]: P(a hits among the top k)
        pre[:, 0, 0] = 1.0
        for k in range(1, m + 1):
            q = p[:, k - 1:k]
            pre[:, k, :] = pre[:, k - 1, :] * (1 - q)
            pre[:, k, 1:] += pre[:, k - 1, :-1] * q
        suf = np.zeros((c, m + 1, m + 2))           # suf[:, k, b]: P(b true links outside the top k)
        suf[:, m, 0], suf[:, m, 1] = 1 - miss, miss
        for k in range(m - 1, -1, -1):
            q = p[:, k:k + 1]
            suf[:, k, :] = suf[:, k + 1, :] * (1 - q)
            suf[:, k, 1:] += suf[:, k + 1, :-1] * q
        exp_f = np.einsum("nka,nkb,kab->nk", pre, suf, tab, optimize=True)
        best[s:s + chunk] = exp_f.argmax(axis=1)
    return best


def efm_keep(s1: np.ndarray, p: np.ndarray, miss: float = 0.0, max_k: int = EFM_MAX_K) -> np.ndarray:
    """Per S1, keep the top-k candidates (by p) that maximize expected F0.5."""
    order = np.lexsort((-p, s1))
    g = s1[order]
    start = np.r_[0, np.flatnonzero(g[1:] != g[:-1]) + 1]
    sizes = np.diff(np.r_[start, len(g)])
    gid = np.repeat(np.arange(len(start)), sizes)
    rank = np.arange(len(g)) - np.repeat(start, sizes)
    top = rank < max_k
    P = np.zeros((len(start), max_k))
    P[gid[top], rank[top]] = p[order][top]
    best_k = _efm_best_k(P, miss)
    keep = np.zeros(len(p), dtype=bool)
    keep[order] = rank < best_k[gid]
    return keep


def _temper(p: np.ndarray, temp: float) -> np.ndarray:
    if temp == 1.0:
        return p
    z = np.log(np.clip(p, 1e-7, 1 - 1e-7) / np.clip(1 - p, 1e-7, 1))
    return (1 / (1 + np.exp(-z / temp))).astype(np.float32)


def efm_decide(s1, t, p, exclusive: bool = True, temp: float = 1.0, miss: float = 0.0) -> np.ndarray:
    ok = exclusive_best(s1, t, p) if exclusive else np.ones(len(p), dtype=bool)
    return ok & efm_keep(s1, np.where(ok, _temper(p, temp), 0.0), miss)


def apply_rule(s1, t, p, dec: dict) -> np.ndarray:
    """Apply a tuned decision rule (as stored in decision.json / stage2_decision.json)."""
    if dec.get("method") == "efm":
        return efm_decide(s1, t, p, dec["exclusive"], dec["temp"], dec["miss"])
    return decide(s1, t, p, dec["thr"], dec["exclusive"], dec.get("t_min", NO_T_MIN), dec.get("alpha", 0.0))


def f05_from_masks(s1, y, keep, n_true, eval_mask, w=None) -> float:
    """Fast macro F0.5 over the S1 rows where eval_mask is True.

    s1: S1 row index per pair, y: 1 for true links, keep: predicted mask, n_true: number of true
    links per S1 row from the ground truth (so links the blocking missed still count as misses).
    w: optional weight per pair for the predicted count — a wrong link to a distractor record
    counts w times, to mimic the test set's higher share of distractors.
    """
    n = len(n_true)
    n_pred = np.bincount(s1[keep], weights=None if w is None else w[keep], minlength=n)[eval_mask].astype(np.float64)
    tp = np.bincount(s1[keep & (y == 1)], minlength=n)[eval_mask].astype(np.float64)
    nt = n_true[eval_mask].astype(np.float64)
    prec = tp / np.maximum(n_pred, 1)
    rec = tp / np.maximum(nt, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        f = np.where(tp > 0, 1.25 * prec * rec / (0.25 * prec + rec), 0.0)
    f = np.where(nt == 0, (n_pred == 0).astype(np.float64), f)
    return float(f.mean())


def tune(s1, t, y, p, n_true, eval_mask, log=print, w=None) -> dict:
    """Grid-search exclusive / thr / t_min / alpha for macro F0.5; returns the best setting."""
    results = []
    for exclusive in (True, False):
        ok, is_top, best = _prepare(s1, t, p, exclusive)
        for thr in np.round(np.arange(0.40, 0.901, 0.025), 3):
            for t_min in (NO_T_MIN, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1):
                for alpha in (0.0, 0.2, 0.4, 0.6):
                    keep = _apply(p, ok, is_top, best, thr, t_min, alpha)
                    results.append((f05_from_masks(s1, y, keep, n_true, eval_mask, w),
                                    float(thr), float(t_min), float(alpha), exclusive))
    results.sort(key=lambda r: r[0], reverse=True)
    plain = max(r for r in results if r[2] == NO_T_MIN and r[3] == 0.0 and r[4])
    log(f"  threshold only (old rule): F0.5 {plain[0]:.4f} at thr={plain[1]}")
    log("  top settings (F0.5, thr, t_min, alpha, exclusive):")
    for r in results[:8]:
        log(f"    {r[0]:.4f}  thr={r[1]:.3f}  t_min={r[2]:.2f}  alpha={r[3]:.1f}  exclusive={r[4]}")
    f, thr, t_min, alpha, exclusive = results[0]
    best = {"method": "threshold", "thr": thr, "t_min": t_min, "alpha": alpha, "exclusive": exclusive,
            "valid_f05": f}
    log("  expected-F0.5 maximization (efm):")
    for temp in (0.5, 0.65, 0.8, 1.0, 1.25):
        for miss in (0.0, 0.03):
            keep = efm_decide(s1, t, p, True, temp, miss)
            fe = f05_from_masks(s1, y, keep, n_true, eval_mask, w)
            log(f"    {fe:.4f}  temp={temp}  miss={miss}")
            if fe > best["valid_f05"]:
                best = {"method": "efm", "temp": temp, "miss": miss, "exclusive": True, "valid_f05": fe,
                        "thr": thr}
    log(f"  chosen rule: {best}")
    return best


def write_id_lists(path, s1_all_ids, pair_s1_ids, pair_t_ids, col: str):
    """Write one row per S1 id (empty list allowed), comma-joined, TAB-separated, UTF-8."""
    lists = (pd.DataFrame({"s1": pair_s1_ids, "t": pair_t_ids}).drop_duplicates()
             .groupby("s1")["t"].agg(",".join))
    out = pd.DataFrame({"source1_entity_id": s1_all_ids})
    out[col] = out["source1_entity_id"].map(lists).fillna("")
    out.to_csv(path, sep="\t", index=False, encoding="utf-8")
    return out
