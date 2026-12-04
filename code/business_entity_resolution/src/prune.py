"""Stage-1 pruning: the candidate set the matching models actually score.

Blocking (blocking.py) returns ~59 candidates per S1. The stage-1 LightGBM scores all of them cheaply,
then only the pairs it is not sure are non-matches go on to the expensive matching models (the
cross-encoders and stage 2): per S1, its TOP_K candidates by stage-1 probability that have
p >= P_FLOOR, plus any pair with p >= P_ANY. Every other pair is treated as a non-match (p = 0).
On held-out S1 this keeps 99.9% of the true links that are in the candidate set.
"""
import numpy as np

from features import group_rank

TOP_K, P_FLOOR, P_ANY = 8, 0.001, 0.01


def select(s1: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Boolean mask of the pairs passed to the matching models (stage-1 probabilities p per S1)."""
    rank, _, _ = group_rank(s1, np.asarray(p, dtype=np.float32))
    return ((rank < TOP_K) & (p >= P_FLOOR)) | (p >= P_ANY)
