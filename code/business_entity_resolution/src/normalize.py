"""Language-agnostic text normalization for business names and addresses.

Nothing here looks at the `country` label, so the same rules apply to US, India
and the unseen France test data. The dictionaries below are hand-written
abbreviation / legal-form lists (domain knowledge), not external lookups.
"""
import json
import re

from unidecode import unidecode

import config

_NON_ALNUM = re.compile(r"[^a-z0-9 ]+")
_SPACES = re.compile(r"\s+")
_WEBSITE = re.compile(r"(?:https?://)?(?:www\.)?([a-z0-9-]+)\.(?:co\.in|com|net|org|in|fr|biz|info|us|co)\b")
_DIGITS = re.compile(r"\d+")
_SINGLE_LETTER_RUN = re.compile(r"\b(?:[a-z] ){1,}[a-z]\b")

# Legal forms / filler words dropped from the "core" name (US, India, France).
LEGAL_WORDS = {
    "llc", "inc", "incorporated", "corp", "corporation", "co", "company", "companies",
    "ltd", "limited", "lp", "llp", "pc", "pllc", "plc", "dba", "the", "and", "of",
    "pvt", "private", "ms", "opc",
    "sarl", "sas", "sasu", "sa", "sci", "eurl", "ei", "cie", "ets", "etablissements",
    "et", "de", "du", "des", "la", "le", "les", "l", "d",
}

# Canonical short forms for common address words.
ADDR_MAP = {
    "street": "st", "str": "st", "road": "rd", "avenue": "ave", "av": "ave", "drive": "dr",
    "lane": "ln", "boulevard": "blvd", "bd": "blvd", "court": "ct", "place": "pl",
    "highway": "hwy", "suite": "ste", "apartment": "apt", "building": "bldg", "floor": "fl",
    "flr": "fl", "number": "no", "near": "nr", "opposite": "opp", "north": "n", "south": "s",
    "east": "e", "west": "w", "saint": "st", "mount": "mt", "circle": "cir", "parkway": "pkwy",
    "terrace": "ter", "square": "sq", "township": "twp", "townshiip": "twp", "rue": "r",
    "allee": "all", "impasse": "imp", "chemin": "ch", "route": "rte", "sector": "sec",
    "cross": "crs", "nagar": "ngr", "colony": "col", "first": "1st",
    "second": "2nd", "third": "3rd", "ground": "grd",
}
ADDR_DROP = {"null", "none", "nan", "na", "the", "of", "and", "de", "du", "des", "la", "le", "les"}

# US states + Indian states/UTs -> short code, so "Texas" == "TX" and "Gujarat" == "GJ".
STATES = {
    "alabama": "al", "alaska": "ak", "arizona": "az", "arkansas": "ar", "california": "ca",
    "colorado": "co", "connecticut": "ct", "delaware": "de", "florida": "fl", "georgia": "ga",
    "hawaii": "hi", "idaho": "id", "illinois": "il", "indiana": "in", "iowa": "ia",
    "kansas": "ks", "kentucky": "ky", "louisiana": "la", "maine": "me", "maryland": "md",
    "massachusetts": "ma", "michigan": "mi", "minnesota": "mn", "mississippi": "ms",
    "missouri": "mo", "montana": "mt", "nebraska": "ne", "nevada": "nv", "new hampshire": "nh",
    "new jersey": "nj", "new mexico": "nm", "new york": "ny", "north carolina": "nc",
    "north dakota": "nd", "ohio": "oh", "oklahoma": "ok", "oregon": "or", "pennsylvania": "pa",
    "rhode island": "ri", "south carolina": "sc", "south dakota": "sd", "tennessee": "tn",
    "texas": "tx", "utah": "ut", "vermont": "vt", "virginia": "va", "washington": "wa",
    "west virginia": "wv", "wisconsin": "wi", "wyoming": "wy", "district of columbia": "dc",
    "andhra pradesh": "ap", "arunachal pradesh": "ar", "assam": "as", "bihar": "br",
    "chhattisgarh": "cg", "goa": "ga", "gujarat": "gj", "haryana": "hr",
    "himachal pradesh": "hp", "jharkhand": "jh", "karnataka": "ka", "kerala": "kl",
    "madhya pradesh": "mp", "maharashtra": "mh", "manipur": "mn", "meghalaya": "ml",
    "mizoram": "mz", "nagaland": "nl", "odisha": "od", "orissa": "od", "punjab": "pb",
    "rajasthan": "rj", "sikkim": "sk", "tamil nadu": "tn", "telangana": "ts", "tripura": "tr",
    "uttar pradesh": "up", "uttarakhand": "uk", "west bengal": "wb", "delhi": "dl",
    "jammu and kashmir": "jk", "chandigarh": "ch", "puducherry": "py", "pondicherry": "py",
}
_STATE_RE = re.compile(r"\b(" + "|".join(sorted(map(re.escape, STATES), key=len, reverse=True)) + r")\b")


_PUNCT = ".,()[]-/&'\"|:;"
_TRANSLIT = None


def native_tokens(s: str):
    """Whitespace tokens with surrounding punctuation stripped (empty tokens dropped)."""
    return [w for w in (x.strip(_PUNCT) for x in s.split()) if w]


def _translit_table() -> dict:
    """Native-script word -> English word, learned from training matches (learn_translit.py)."""
    global _TRANSLIT
    if _TRANSLIT is None:
        path = config.WORK_DIR / "translit.json"
        _TRANSLIT = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    return _TRANSLIT


def translate_native(raw: str) -> str:
    """Replace known native-script words by their English originals; others are left as they are
    (unidecode + the phonetic skeleton still handle them)."""
    if raw.isascii():
        return raw
    table = _translit_table()
    return " ".join(table.get(w, w) for w in native_tokens(raw))


def is_non_latin(s: str) -> bool:
    """True if the string contains letters outside the Latin script (Devanagari, Tamil, ...)."""
    return any(ord(ch) > 0x24F and ch.isalpha() for ch in s)


def to_ascii(s: str) -> str:
    """Transliterate to ASCII (é->e, पायोनियर->paayoniyr). Fast path for pure-ASCII strings."""
    return s if s.isascii() else unidecode(s)


# Digit-for-letter noise inside words ("P0lymers", "T0urs", "VENE1", "CHEM1"): undo it so the word
# matches again and its digit is not mistaken for a house number. Ordinals / unit codes stay.
_LEET = str.maketrans("013457", "oieast")
_ORDINAL = re.compile(r"^\d+(st|nd|rd|th|er|e|eme|bis|ter)?$")
_MIXED = re.compile(r"^(?=.*[a-z])(?=.*\d)[a-z0-9]+$")


def _deleet_token(tok: str) -> str:
    """'p0lymers' -> 'polymers', 'vene1' -> 'venei'; '12th', '2nd', 'a404', 'rz142', '404a' unchanged."""
    if not _MIXED.match(tok) or _ORDINAL.match(tok) or tok[0].isdigit():
        return tok
    if sum(ch.isalpha() for ch in tok) < 3:
        return tok
    return tok.translate(_LEET)


def deleet(s: str) -> str:
    return " ".join(_deleet_token(t) for t in s.split())


def _join_single_letters(s: str) -> str:
    """'l l c' -> 'llc', 's p enterprises' -> 'sp enterprises' (acronyms written with dots)."""
    return _SINGLE_LETTER_RUN.sub(lambda m: m.group(0).replace(" ", ""), s)


def clean_name(raw: str) -> str:
    """Lowercase ASCII name with punctuation removed and websites reduced to their label."""
    s = to_ascii(translate_native(raw)).lower().replace("&", " and ")
    s = _WEBSITE.sub(r"\1 ", s)
    s = s.replace("'", "").replace("`", "")
    s = _NON_ALNUM.sub(" ", s)
    s = deleet(_SPACES.sub(" ", s).strip())
    return _join_single_letters(s)


def skeleton(tok: str) -> str:
    """Phonetic consonant skeleton of one token, robust to transliteration and typos.

    'pioneer'/'paayoniyr' -> 'pnr', 'limited'/'limittedd' -> 'lmtd', 'tech'/'ttek' -> 'tk'.
    """
    if not tok:
        return tok
    t = tok.replace("ph", "f").replace("ck", "k").replace("q", "k").replace("x", "ks")
    t = t.replace("c", "k").replace("z", "s").replace("w", "v")
    t = re.sub(r"([bdfgjklmnprstv])h", r"\1", t)          # drop aspirate h: th->t, sh->s
    t = re.sub(r"m(?=[pbkgtd])", "n", t)                   # anusvara: impex ~ inpeks
    t = t[0] + re.sub(r"[aeiouyh]", "", t[1:])
    return re.sub(r"(.)\1+", r"\1", t)


# Skeletons of legal words so transliterated 'praaivett limittedd' is also dropped.
LEGAL_SKELETONS = {skeleton(w) for w in LEGAL_WORDS if len(w) > 3} | {"lmt", "prvt", "pvt", "ltd"}


def core_name(clean: str) -> str:
    """Name without legal forms / filler words; falls back to the clean name if nothing is left."""
    toks = [t for t in clean.split() if t not in LEGAL_WORDS and skeleton(t) not in LEGAL_SKELETONS]
    return " ".join(toks) if toks else clean


def skeleton_name(core: str) -> str:
    """Space-joined skeletons of the core-name tokens."""
    return " ".join(skeleton(t) for t in core.split())


def clean_address(raw: str) -> str:
    """Lowercase ASCII address with native-script words dropped and abbreviations canonicalized."""
    # Native-script words in addresses are (almost always) the state name; drop them.
    if not raw.isascii():
        raw = " ".join(w for w in raw.split() if not is_non_latin(w))
    s = to_ascii(raw).lower()
    s = s.replace("&", " and ")
    s = _NON_ALNUM.sub(" ", s)
    s = deleet(_SPACES.sub(" ", s).strip())
    s = _STATE_RE.sub(lambda m: STATES[m.group(1)], s)
    toks = [ADDR_MAP.get(t, t) for t in s.split() if t not in ADDR_DROP]
    return " ".join(toks)


def address_numbers(raw: str) -> str:
    """Unique digit groups in order of appearance ('A/##404, 12th Main' -> '404 12').

    Digits inside words with digit-for-letter noise ('VENE1', 'CHEM1') are not numbers.
    """
    seen = []
    for tok in _NON_ALNUM.sub(" ", to_ascii(raw).lower()).split():
        if _deleet_token(tok) != tok:
            continue
        for n in _DIGITS.findall(tok):
            n = n.lstrip("0") or "0"
            if n not in seen:
                seen.append(n)
    return " ".join(seen)


def normalize_record(name: str, addr: str):
    """All derived fields for one record: (name_clean, name_core, name_skel, addr_clean, addr_nums, name_nonlatin)."""
    nc = clean_name(name)
    core = core_name(nc)
    return nc, core, skeleton_name(core), clean_address(addr), address_numbers(addr), is_non_latin(name)
