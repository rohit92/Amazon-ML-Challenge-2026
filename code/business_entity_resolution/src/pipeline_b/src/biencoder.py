"""Bi-encoder helpers (PyTorch + HF transformers, no sentence-transformers needed).

Base model: sentence-transformers/all-MiniLM-L6-v2 (Apache-2.0, 22M params),
fine-tuned contrastively on train pairs. Mean pooling + L2 normalisation.
"""
import numpy as np

from common import log

BASE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def _torch():
    import torch
    return torch


def amp_dtype():
    """bf16 on Ampere or newer (RTX 30xx/40xx, A-series, RTX 6000 Ada); fp16 on older
    cards such as Turing (Quadro RTX 6000, RTX 20xx, T4), which have no native bf16."""
    torch = _torch()
    if not torch.cuda.is_available():
        return torch.float32
    return torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16


def grad_scaler():
    """Loss scaler, needed only for fp16 training (no-op with bf16)."""
    torch = _torch()
    return torch.amp.GradScaler("cuda", enabled=amp_dtype() == torch.float16)


class Enc:
    """Factory for the pooled encoder module (defined lazily so torch is optional)."""

    @staticmethod
    def build(path):
        torch = _torch()
        from transformers import AutoModel, AutoTokenizer

        dt = amp_dtype()

        class _Enc(torch.nn.Module):
            def __init__(self, m):
                super().__init__()
                self.m = m

            def forward(self, input_ids, attention_mask):
                with torch.autocast("cuda", dtype=dt, enabled=input_ids.is_cuda):
                    h = self.m(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
                mask = attention_mask.unsqueeze(-1).to(h.dtype)
                e = (h * mask).sum(1) / mask.sum(1).clamp(min=1)
                return torch.nn.functional.normalize(e.float(), dim=-1)

        tok = AutoTokenizer.from_pretrained(path)
        return _Enc(AutoModel.from_pretrained(path)), tok


def encode_hf(texts, model_dir, batch=1024, max_len=64):
    """Encode texts with all visible GPUs (DataParallel). Returns float16 [n, d]."""
    torch = _torch()
    enc, tok = Enc.build(model_dir)
    enc = enc.cuda().eval()
    ng = torch.cuda.device_count()
    model = torch.nn.DataParallel(enc) if ng > 1 else enc
    n = len(texts)
    order = np.argsort(np.fromiter((len(t) for t in texts), np.int32, n), kind="stable")
    dim = enc.m.config.hidden_size
    out = np.empty((n, dim), np.float16)
    with torch.inference_mode():
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            t = tok([texts[i] for i in idx], padding=True, truncation=True,
                    max_length=max_len, return_tensors="pt")
            e = model(t["input_ids"].cuda(non_blocking=True),
                      t["attention_mask"].cuda(non_blocking=True))
            out[idx] = e.half().cpu().numpy()
            if (s // batch) % 500 == 0:
                log(f"    encoded {s + len(idx):,}/{n:,}")
    return out


def encode_tfidf(texts, dim=64):
    """CPU fallback (smoke tests only): char 3-gram TF-IDF + SVD."""
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import normalize
    x = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 3), sublinear_tf=True).fit_transform(texts)
    z = TruncatedSVD(n_components=min(dim, x.shape[1] - 1), random_state=0).fit_transform(x)
    return normalize(z).astype(np.float16)


def knn(q, db, k, device=None, target_bytes=4e9):
    """Exact inner-product top-k of rows of q against db (both L2-normalised).
    Returns (idx int64 [nq, k], sim float32 [nq, k]); missing slots are -1 / -inf."""
    nq, nd = len(q), len(db)
    kk = min(k, nd)
    idx = np.full((nq, k), -1, np.int64)
    sim = np.full((nq, k), -np.inf, np.float32)
    if nq == 0 or nd == 0:
        return idx, sim
    qbs = int(max(64, min(8192, target_bytes // (nd * 2))))
    if device is not None:
        torch = _torch()
        with torch.inference_mode():
            dbt = torch.from_numpy(np.ascontiguousarray(db)).to(device)
            for s in range(0, nq, qbs):
                qt = torch.from_numpy(np.ascontiguousarray(q[s:s + qbs])).to(device)
                v, i = torch.topk(qt @ dbt.T, kk, dim=1)
                idx[s:s + qbs, :kk] = i.cpu().numpy()
                sim[s:s + qbs, :kk] = v.float().cpu().numpy()
            del dbt
            torch.cuda.empty_cache()
    else:
        dbf = db.astype(np.float32)
        for s in range(0, nq, qbs):
            m = q[s:s + qbs].astype(np.float32) @ dbf.T
            part = np.argpartition(-m, kk - 1, axis=1)[:, :kk]
            pv = np.take_along_axis(m, part, 1)
            o = np.argsort(-pv, axis=1)
            idx[s:s + qbs, :kk] = np.take_along_axis(part, o, 1)
            sim[s:s + qbs, :kk] = np.take_along_axis(pv, o, 1)
    return idx, sim
