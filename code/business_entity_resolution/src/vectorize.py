"""Fast parallel TF-IDF built on HashingVectorizer (no vocabulary to fit, so chunks run in parallel)."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import HashingVectorizer

N_FEATURES = 2 ** 22
CHUNK = 100_000


def name_tokens(text: str):
    """Tokens for a name given as 'core name|skeleton'.

    words      'haven', 'exim'            exact word evidence
    k_<skel>   'k_hvn', 'k_eksm'          transliteration / vowel typos
    c_<4gram>  'c_have', 'c_aven', ...    typos inside a word, words glued together (websites)
    """
    core, _, skel = text.partition("|")
    toks = core.split()
    toks += ["k_" + s for s in skel.split()]
    joined = core.replace(" ", "")
    toks += ["c_" + joined[i:i + 4] for i in range(len(joined) - 3)]
    return toks


def addr_tokens(text: str):
    """Address words plus adjacent word pairs ('404_prathna' is far rarer than '404' or 'prathna')."""
    w = text.split()
    return w + [w[i] + "_" + w[i + 1] for i in range(len(w) - 1)]


def _make_hasher(kind: str) -> HashingVectorizer:
    analyzer = {"name": name_tokens, "addr": addr_tokens}[kind]
    return HashingVectorizer(n_features=N_FEATURES, analyzer=analyzer, alternate_sign=False, norm=None,
                             dtype=np.float32)


def _hash_chunk(args):
    kind, texts = args
    return _make_hasher(kind).transform(texts).tocsr()


def hash_counts(texts, kind: str, pool: ProcessPoolExecutor) -> sp.csr_matrix:
    """Term-count matrix for `texts` (list of str), hashed in parallel chunks."""
    jobs = [(kind, texts[i:i + CHUNK]) for i in range(0, len(texts), CHUNK)]
    parts = list(pool.map(_hash_chunk, jobs))
    return sp.vstack(parts, format="csr") if parts else sp.csr_matrix((0, N_FEATURES), dtype=np.float32)


def tfidf(counts: sp.csr_matrix, max_df: float = 0.005, min_df: int = 2) -> sp.csr_matrix:
    """Sublinear-TF * smooth-IDF, L2-normalized rows; terms that are too common/rare are zeroed.

    Pruning very common terms (df > max_df * n_docs) is what keeps the top-K sparse product
    fast: their posting lists would otherwise be millions long and carry almost no signal.
    """
    X = counts.tocsr(copy=True)
    n = X.shape[0]
    df = np.bincount(X.indices, minlength=X.shape[1])
    idf = (np.log((1 + n) / (1 + df)) + 1).astype(np.float32)
    keep = (df >= min_df) & (df <= max_df * n)
    idf[~keep] = 0.0
    X.data = (1 + np.log(X.data)) * idf[X.indices]
    X.eliminate_zeros()
    norms = np.sqrt(np.asarray(X.multiply(X).sum(axis=1)).ravel())
    norms[norms == 0] = 1.0
    X = sp.diags(1.0 / norms.astype(np.float32)) @ X
    return X.tocsr().astype(np.float32)


def rowwise_cosine(A: sp.csr_matrix, B: sp.csr_matrix, ia: np.ndarray, ib: np.ndarray,
                   chunk: int = 2_000_000) -> np.ndarray:
    """cos(A[ia[k]], B[ib[k]]) for every k (rows are already L2-normalized)."""
    out = np.empty(len(ia), dtype=np.float32)
    for s in range(0, len(ia), chunk):
        e = s + chunk
        out[s:e] = np.asarray(A[ia[s:e]].multiply(B[ib[s:e]]).sum(axis=1)).ravel()
    return out
