"""Shared utilities: paths, IO, text normalisation, post-processing and the F0.5 metric.

All stages import this module. Paths are controlled by env vars so the same code
runs from any directory:
    BER_DATA  folder containing train/ and test/          (default: dataset)
    BER_WORK  scratch folder for intermediate artefacts   (default: work)
    BER_OUT   folder for the two submission TSVs          (default: output)
"""
import csv
import os
import re
import time
import unicodedata

import numpy as np
import pandas as pd
from unidecode import unidecode

DATA = os.environ.get("BER_DATA", "dataset")
WORK = os.environ.get("BER_WORK", "work")
OUT = os.environ.get("BER_OUT", "output")
os.makedirs(WORK, exist_ok=True)


P_LO = 0.01   # stage-2 re-scores pairs with stage-1 probability >= P_LO


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def wpath(name):
    return os.path.join(WORK, name)


# --------------------------------------------------------------------- IO
def read_tsv(path):
    """Read a challenge TSV as all-string columns (no quote handling, no NaN)."""
    return pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False,
                       quoting=csv.QUOTE_NONE, encoding="utf-8", encoding_errors="replace")


def load_split_raw(split):
    """Concatenate S1, S2, S3 of a split. Row position = global record index."""
    frames = []
    for k in (1, 2, 3):
        df = read_tsv(os.path.join(DATA, split, f"{split}_source{k}.tsv"))
        df["src"] = np.int8(k)
        frames.append(df)
        log(f"  {split}_source{k}: {len(df):,} rows")
    return pd.concat(frames, ignore_index=True)


# ------------------------------------------------------- normalisation maps
INDIC_RE = re.compile(r"[\u0900-\u0DFF]")          # Devanagari .. Malayalam blocks
ALIAS_RE = re.compile(r"\b(?:a/k/a|f/k/a|d/b/a|aka|fka|dba|formerly known as)\b", re.I)
TLD_RE = re.compile(r"^(?:www\.)?([a-z0-9][a-z0-9\-]*)\.(?:com|net|org|in|co|fr|biz|info|io|us)$")
NONALNUM_RE = re.compile(r"[^a-z0-9]+")
LONGNUM_RE = re.compile(r"\b\d{5,}\b")
NDEG_RE = re.compile(r"\b[Nn]\s*[°º]")
NULL_RE = re.compile(r"<?\bnull\b>?|\bn/a\b|\bnone\b")
DIGALPHA_RE = re.compile(r"(\d)([a-z])")
ALPHADIG_RE = re.compile(r"([a-z])(\d)")
PUNCT = ".,;:!?()[]{}\"'`-_/\\|#*<>"

# legal forms -> canonical token (applied to names)
LEGAL = {
    "private": "pvt", "pvt": "pvt", "pte": "pvt", "limited": "ltd", "ltd": "ltd", "ltda": "ltd",
    "llc": "llc", "inc": "inc", "incorporated": "inc", "corporation": "corp", "corp": "corp",
    "company": "co", "co": "co", "llp": "llp", "lp": "lp", "pc": "pc", "pllc": "pllc", "plc": "plc",
    "sarl": "sarl", "sarlu": "sarl", "sas": "sas", "sasu": "sasu", "eurl": "eurl", "sa": "sa",
    "sci": "sci", "ei": "ei", "cie": "cie", "compagnie": "cie", "gmbh": "gmbh", "ag": "ag",
    "bv": "bv", "pty": "pty",
}
LEGAL_SET = set(LEGAL.values())
# tokens removed for the "core" name (legal forms, honorifics, generic injected words)
NOISE = LEGAL_SET | {"smt", "shri", "mr", "mrs", "ms", "dr", "the", "and", "of", "et",
                     "center", "centre", "services", "service", "partners", "india", "france"}

US_STATES = {
    "alabama": "al", "alaska": "ak", "arizona": "az", "arkansas": "ar", "california": "ca",
    "colorado": "co", "connecticut": "ct", "delaware": "de", "florida": "fl", "georgia": "ga",
    "hawaii": "hi", "idaho": "id", "illinois": "il", "indiana": "in", "iowa": "ia", "kansas": "ks",
    "kentucky": "ky", "louisiana": "la", "maine": "me", "maryland": "md", "massachusetts": "ma",
    "michigan": "mi", "minnesota": "mn", "mississippi": "ms", "missouri": "mo", "montana": "mt",
    "nebraska": "ne", "nevada": "nv", "new hampshire": "nh", "new jersey": "nj",
    "new mexico": "nm", "new york": "ny", "north carolina": "nc", "north dakota": "nd",
    "ohio": "oh", "oklahoma": "ok", "oregon": "or", "pennsylvania": "pa", "rhode island": "ri",
    "south carolina": "sc", "south dakota": "sd", "tennessee": "tn", "texas": "tx", "utah": "ut",
    "vermont": "vt", "virginia": "va", "washington": "wa", "west virginia": "wv",
    "wisconsin": "wi", "wyoming": "wy", "district of columbia": "dc",
}
IN_STATES = {
    "andhra pradesh": "ap", "arunachal pradesh": "ar", "assam": "as", "bihar": "br",
    "chhattisgarh": "cg", "goa": "ga", "gujarat": "gj", "haryana": "hr", "himachal pradesh": "hp",
    "jharkhand": "jh", "karnataka": "ka", "kerala": "kl", "keralam": "kl", "madhya pradesh": "mp",
    "maharashtra": "mh", "manipur": "mn", "meghalaya": "ml", "mizoram": "mz", "nagaland": "nl",
    "odisha": "od", "orissa": "od", "punjab": "pb", "rajasthan": "rj", "sikkim": "sk",
    "tamil nadu": "tn", "telangana": "tg", "tripura": "tr", "uttar pradesh": "up",
    "uttarakhand": "uk", "uttaranchal": "uk", "west bengal": "wb", "delhi": "dl",
    "jammu and kashmir": "jk", "jammu kashmir": "jk", "chandigarh": "ch", "puducherry": "py",
    "pondicherry": "py",
}
CITY_ALIAS = {
    "calcutta": "kolkata", "bombay": "mumbai", "madras": "chennai", "bangalore": "bengaluru",
    "gurgaon": "gurugram", "poona": "pune", "cuddapah": "kadapa", "trivandrum": "thiruvananthapuram",
    "cochin": "kochi", "mysore": "mysuru", "baroda": "vadodara", "allahabad": "prayagraj",
}
PHRASES = {**US_STATES, **IN_STATES, **CITY_ALIAS}
PHRASE_RE = re.compile(r"(?<= )(" + "|".join(sorted(map(re.escape, PHRASES), key=len, reverse=True))
                       + r")(?= )")

# French departments -> region, applied to whole comma segments only (S1 writes the region,
# S2/S3 often the department: "Lille, Hauts-de-France" vs "LILLE, Nord"). Found in the data:
# ~32% of agreed France matches had this mismatch. Segment-exact, so "Rue du Nord" is untouched.
SEGMENT_MAP = {k: v for v, ks in {
    "Hauts-de-France": ["nord", "pas de calais", "somme", "oise", "aisne"],
    "Nouvelle-Aquitaine": ["gironde", "landes", "pyrenees atlantiques", "dordogne", "lot et garonne",
                           "charente maritime", "charente", "vienne", "deux sevres", "haute vienne"],
    "Pays de la Loire": ["loire atlantique", "maine et loire", "vendee", "sarthe", "mayenne"],
}.items() for k in ks}


def _seg_key(x):
    return NONALNUM_RE.sub(" ", unidecode(x).lower()).strip()


ADDR_MAP = {
    # street types (US / India)
    "street": "st", "str": "st", "saint": "st", "road": "rd", "avenue": "ave", "av": "ave",
    "avn": "ave", "drive": "dr", "drv": "dr", "lane": "ln", "court": "ct", "boulevard": "blvd",
    "bd": "blvd", "boul": "blvd", "place": "pl", "circle": "cir", "circ": "cir", "highway": "hwy",
    "parkway": "pkwy", "terrace": "ter", "terr": "ter", "trail": "trl", "square": "sq",
    "cove": "cv", "point": "pt", "mount": "mt", "fort": "ft", "floor": "fl", "flr": "fl",
    "north": "n", "south": "s", "east": "e", "west": "w", "sector": "sec", "opposite": "opp",
    "nr": "near",
    # French
    "r": "rue", "allee": "allee", "all": "allee", "route": "rte", "impasse": "imp",
    "chemin": "ch", "q": "quai", "qu": "quai", "marechal": "mal", "general": "gen", "gal": "gen",
    "docteur": "dr", "sainte": "ste",
}
ADDR_DROP = {"no", "nos", "num", "number", "city", "township", "twp", "cdp", "unit", "apt",
             "apartment", "suite", "flat", "door", "plot", "house", "hno", "bldg", "building",
             "null", "na", "pmb"}


def is_indic(s):
    return bool(INDIC_RE.search(s))


def _translit_tokens(s, tdict):
    out = []
    for t in s.split():
        if INDIC_RE.search(t):
            key = t.strip(PUNCT)
            out.append(tdict.get(key) or unidecode(key))
        else:
            out.append(t)
    return " ".join(out)


def _collapse_letters(toks):
    """'s a r l' -> 'sarl', 'l l c' -> 'llc'; a lone single letter is kept."""
    out, run = [], []
    for t in toks + [""]:
        if len(t) == 1 and t.isalpha():
            run.append(t)
            continue
        if run:
            r = "".join(run)
            for lg in ("llc", "sarl", "sasu", "sas", "inc", "llp", "pllc", "sci", "pc", "lp", "sa"):
                if len(r) > len(lg) and len(r) % len(lg) == 0 and r == lg * (len(r) // len(lg)):
                    out.extend([lg] * (len(r) // len(lg)))
                    break
            else:
                out.append(r)
            run = []
        if t:
            out.append(t)
    return out


def norm_name(raw, tdict):
    """Return (name_n, name_core, legal, is_domain)."""
    s = unicodedata.normalize("NFKC", raw).strip()
    if "|" in s:                                   # "NAME | www.site.com"
        parts = [p for p in s.split("|") if p.strip()]
        s = parts[0] if parts else ""
    m = ALIAS_RE.search(s)                         # "Xyz a/k/a Real Name LLC"
    if m and s[m.end():].strip():
        s = s[m.end():]
    if INDIC_RE.search(s):
        s = _translit_tokens(s, tdict)
    s = unidecode(s).lower().replace("&", " and ")
    dom, toks = 0, []
    for t in s.split():
        mm = TLD_RE.match(t.strip(".,;:()[]"))
        if mm:
            t, dom = mm.group(1), 1
        elif t.startswith("#") and len(t) > 4 and t[1:].isalnum() and not t[1:].isdigit():
            t, dom = t[1:], 1
        toks.append(t)
    s = LONGNUM_RE.sub(" ", " ".join(toks))
    toks = _collapse_letters(NONALNUM_RE.sub(" ", s).split())
    toks = [LEGAL.get(t, t) for t in toks]
    toks = [t for i, t in enumerate(toks) if i == 0 or t != toks[i - 1]]
    core = [t for t in toks if t not in NOISE] or toks
    legal = " ".join(sorted({t for t in toks if t in LEGAL_SET}))
    return " ".join(toks), " ".join(core), legal, dom


def norm_addr(raw, adict):
    """Return (addr_n, list_of_number_tokens)."""
    s = unicodedata.normalize("NFKC", raw)
    if INDIC_RE.search(s):
        parts = []
        for p in s.split(","):
            q = p.strip()
            if INDIC_RE.search(q):
                q = adict.get(q) or unidecode(q)
            parts.append(q)
        s = ", ".join(parts)
    parts = s.split(",")
    keys = [_seg_key(p) for p in parts]
    if any(k in SEGMENT_MAP for k in keys):
        s = ",".join(SEGMENT_MAP.get(k, p) for k, p in zip(keys, parts))
    s = NDEG_RE.sub(" ", s).replace("°", " ").replace("º", " ")
    s = unidecode(s).lower()
    s = NULL_RE.sub(" ", s)
    s = DIGALPHA_RE.sub(r"\1 \2", s)
    s = ALPHADIG_RE.sub(r"\1 \2", s)
    s = " " + NONALNUM_RE.sub(" ", s) + " "
    s = PHRASE_RE.sub(lambda mm: PHRASES[mm.group(1)], s)
    toks = []
    for t in s.split():
        if t.isdigit():
            t = t.lstrip("0") or "0"
        else:
            t = ADDR_MAP.get(t, t)
            if t in ADDR_DROP:
                continue
        toks.append(t)
    return " ".join(toks), [t for t in toks if t.isdigit()]


def emb_texts(recs):
    """Text fed to the bi-encoder."""
    return (recs["name_n"] + " | " + recs["addr_n"]).tolist()


# ------------------------------------------------- post-processing + metric
def assign_best(a, b, p):
    """Indices of pairs where a is the highest-scoring S1 for that S2/S3 record b
    (each S2/S3 record belongs to at most one S1, verified on train)."""
    order = np.lexsort((-p, b))
    bs = b[order]
    first = np.ones(len(order), bool)
    first[1:] = bs[1:] != bs[:-1]
    return order[first]


def top_flags(a, p, idx):
    """For the pairs idx, flag each S1's highest-probability pair."""
    aa, pp = a[idx], p[idx]
    o = np.lexsort((-pp, aa))
    first = np.ones(len(o), bool)
    first[1:] = aa[o][1:] != aa[o][:-1]
    top = np.empty(len(idx), bool)
    top[o] = first
    return top


def select_pairs(a, b, p, t_top, t_other, idx=None, top=None):
    """Apply assignment + thresholds. Returns indices of accepted pairs.
    t_top applies to each S1's best candidate, t_other to the rest."""
    if idx is None:
        idx = assign_best(a, b, p)
    if top is None:
        top = top_flags(a, p, idx)
    pp = p[idx]
    keep = np.where(top, pp >= t_top, pp >= t_other)
    return idx[keep]


def macro_f05(eval_s1, n_true, sel_a, sel_y, sel_w=None):
    """Macro F0.5 over eval_s1 (sorted unique S1 global indices).
    n_true: #true matches per eval_s1 entity. sel_a/sel_y: S1 index and label of
    every predicted pair. Per entity F = 1.25*TP / (0.25*G + P); G=P=0 gives 1.
    sel_w (optional) weights predicted pairs in P, e.g. ghost false positives count
    ghost_w times to mimic the higher ghost density of the test set."""
    pos = np.searchsorted(eval_s1, sel_a)
    n = len(eval_s1)
    P = np.bincount(pos, weights=sel_w, minlength=n).astype(np.float64)
    TP = np.bincount(pos, weights=sel_y.astype(np.float64), minlength=n)
    G = n_true.astype(np.float64)
    f = np.where((G == 0) & (P == 0), 1.0, 1.25 * TP / np.maximum(0.25 * G + P, 1e-12))
    return float(f.mean())


def per_entity_f(eval_s1, n_true, sel_a, sel_y, sel_w=None):
    """Per-entity F0.5 array (same formula as macro_f05) plus P and TP counts."""
    pos = np.searchsorted(eval_s1, sel_a)
    n = len(eval_s1)
    P = np.bincount(pos, weights=sel_w, minlength=n).astype(np.float64)
    TP = np.bincount(pos, weights=sel_y.astype(np.float64), minlength=n)
    G = n_true.astype(np.float64)
    f = np.where((G == 0) & (P == 0), 1.0, 1.25 * TP / np.maximum(0.25 * G + P, 1e-12))
    return f, P, TP


def select_expected_f(a, b, p, lam=1.0, pmin=0.0, idx=None):
    """Per-S1 decision maximising plug-in expected F0.5.
    After assignment, candidates of each S1 are sorted by p; keeping the top k gives
    E[F_k] ~ 1.25*sum(p_1..p_k) / (0.25*lam*sum(p_all) + k), keeping none gives
    P(no match) = prod(1 - p_i). The best option is chosen per S1 (lam tunes calibration)."""
    if idx is None:
        idx = assign_best(a, b, p)
    idx = idx[p[idx] >= pmin]
    if len(idx) == 0:
        return idx
    aa, pp = a[idx], p[idx].astype(np.float64)
    o = np.lexsort((-pp, aa))
    aa, pp, io = aa[o], pp[o], idx[o]
    start = np.ones(len(aa), bool)
    start[1:] = aa[1:] != aa[:-1]
    st = np.where(start)[0]
    gid = np.cumsum(start) - 1
    cp = np.cumsum(pp)
    cpg = cp - (cp[st] - pp[st])[gid]
    k = np.arange(len(pp)) - st[gid] + 1
    S = np.add.reduceat(pp, st)[gid]
    fk = 1.25 * cpg / (0.25 * lam * S + k)
    f0 = np.exp(np.add.reduceat(np.log1p(-np.clip(pp, 0, 1 - 1e-9)), st))
    best = np.maximum.reduceat(fk, st)
    hit = np.where(fk >= best[gid] - 1e-12, k, 10 ** 9)
    kstar = np.minimum.reduceat(hit, st)
    kstar = np.where(best > f0, kstar, 0)
    return io[k <= kstar[gid]]


def apply_rule(a, b, p, th, idx=None):
    """Apply the decision rule stored in thresholds.json."""
    if th.get("rule", "thr") == "ef":
        return select_expected_f(a, b, p, lam=th.get("lam") or 1.0, pmin=th.get("pmin") or 0.0, idx=idx)
    return select_pairs(a, b, p, th["t_top"], th["t_other"], idx=idx)


def ghost_weight():
    """How many times more ownerless S2/S3 records ('ghosts') each test S1 faces than a
    train S1, assuming test has the same true matches per S1 as train. Estimated from
    file sizes only (no labels): ((S2+S3)/S1 - matches/S1) test / same for train.
    Override with env BER_GHOST_W."""
    if os.environ.get("BER_GHOST_W"):
        return float(os.environ["BER_GHOST_W"])

    def rows(split, k):
        n = 0
        with open(os.path.join(DATA, split, f"{split}_source{k}.tsv"), "rb") as f:
            for chunk in iter(lambda: f.read(1 << 24), b""):
                n += chunk.count(b"\n")
        return n - 1
    n1tr, n1te = rows("train", 1), rows("test", 1)
    n23tr = rows("train", 2) + rows("train", 3)
    n23te = rows("test", 2) + rows("test", 3)
    m = len(np.load(wpath("train_gt.npz"))["a"]) / n1tr
    w = (n23te / n1te - m) / (n23tr / n1tr - m)
    log(f"ghost density: train {n23tr / n1tr - m:.3f}/S1, test ~{n23te / n1te - m:.3f}/S1 "
        f"-> ghost weight {w:.3f}")
    return float(np.clip(w, 1.0, 5.0))


def eval_metrics(ev, n_true, sel_a, sel_y, ev_country=None, sel_w=None, ghost_w=None):
    """Leaderboard-style metrics on a labelled evaluation fold. With sel_w, the first
    row is the test-like score (ghost false positives weighted ghost_w times)."""
    f, P, TP = per_entity_f(ev, n_true, sel_a, sel_y)
    G = n_true.astype(np.float64)
    hp, hg = P > 0, G > 0
    m = {}
    if sel_w is not None:
        fw = per_entity_f(ev, n_true, sel_a, sel_y, sel_w)[0]
        m[f"Macro F0.5 TEST-LIKE (ghost x{ghost_w:.2f})"] = fw.mean()
    m.update({
        "Macro F0.5 train-like": f.mean(),
        "Macro precision (S1 with predictions)": (TP[hp] / P[hp]).mean() if hp.any() else float("nan"),
        "Macro recall (S1 with true matches)": (TP[hg] / G[hg]).mean() if hg.any() else float("nan"),
        "S1 fully correct (F = 1)": (f >= 1 - 1e-9).mean(),
        "Singletons predicted empty": ((P == 0) & ~hg).sum() / max(1, (~hg).sum()),
        "Matched S1 predicted empty": ((P == 0) & hg).sum() / max(1, hg.sum()),
        "True pairs found (TP)": int(TP.sum()),
        "Wrong pairs predicted (FP)": int(P.sum() - TP.sum()),
        "True pairs missed (FN)": int(G.sum() - TP.sum()),
    })
    if ev_country is not None:
        for c in sorted(set(ev_country)):
            mm = ev_country == c
            m[f"Macro F0.5 [{c}]"] = f[mm].mean()
    m["S1 entities evaluated"] = len(ev)
    return m


def print_table(title, cols):
    """cols: {column name: metrics dict}. Prints an aligned table to the terminal."""
    rows = list(next(iter(cols.values())).keys())
    w0 = max(len(r) for r in rows) + 2
    ws = [max(14, len(c) + 2) for c in cols]

    def fmt(v):
        if isinstance(v, (int, np.integer)):
            return f"{v:,}"
        return f"{v:.5f}"
    line = "+" + "-" * w0 + "+" + "+".join("-" * w for w in ws) + "+"
    out = [line, "|" + f" {title}".ljust(w0 + sum(ws) + len(ws)) + "|", line,
           "|" + " Metric".ljust(w0) + "|" + "|".join(f" {c}".ljust(w) for c, w in zip(cols, ws)) + "|",
           line]
    for r in rows:
        out.append("|" + f" {r}".ljust(w0) + "|" +
                   "|".join(f"{fmt(cols[c].get(r, float('nan')))} ".rjust(w) for c, w in zip(cols, ws)) + "|")
    out.append(line)
    txt = "\n".join(out)
    print("\n" + txt + "\n", flush=True)
    return txt
