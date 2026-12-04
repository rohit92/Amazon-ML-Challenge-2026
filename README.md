# Business Entity Resolution at 10M-record scale

**Amazon ML Challenge 2026** · Team **Octave** · Built by **Rohit Raj** (IIIT Allahabad)

I designed and implemented the whole system end to end: data analysis, both pipelines, the cross-encoders, the ensemble, the France adaptation and the final decision rule.

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-4.7-2c8ebb)
![PyTorch](https://img.shields.io/badge/PyTorch-2.10-EE4C2C?logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/HF%20Transformers-4.51-FFD21E)
![Final score](https://img.shields.io/badge/final%20macro%20F0.5-0.987026-2ea44f)

Link every business in a reference list (Source 1) to all of its noisy copies in two vendor feeds (Source 2 and Source 3), across the US, India and an unlabeled third country (France), without linking look-alike decoys.

| | |
|---|---|
| **Final leaderboard score** | **0.987026** macro F0.5 |
| **Starting score** | 0.954 (blocking + LightGBM) |
| **Leaderboard rank** | 248 at 0.985356 (snapshot on 27 Sep 2026, ~14:00 IST, before the last four improvements) |
| **Test scale** | 1.73M S1 entities, 9.97M S2+S3 records, 17.3 × 10¹² possible pairs |
| **Pairs scored** | 25.1 per S1 (43.5M on test), with ~99.7% of true links kept |
| **Models** | LightGBM, fine-tuned `multilingual-e5-small` cross-encoders (118M); all MIT / Apache-2.0, run offline |

---

## Contents

1. [The problem](#1-the-problem)
2. [What the data showed](#2-what-the-data-showed)
3. [Architecture](#3-architecture)
4. [Code walkthrough: what each block does and why](#4-code-walkthrough-what-each-block-does-and-why)
5. [Results](#5-results)
6. [What did not work](#6-what-did-not-work)
7. [Lessons](#7-lessons)
8. [Repository layout](#8-repository-layout)
9. [Reproduce](#9-reproduce)
10. [Compliance and references](#10-compliance-and-references)

---

## 1. The problem

Each record has `entity_id, business_name, business_address, country`. There are no shared IDs between sources.

- **Input:** S1 is a deduplicated reference list. S2 ("vendor A format") and S3 ("vendor B format") contain noisy copies of S1 businesses mixed with look-alike distractors that belong to nobody.
- **Output:** for every S1 entity, the list of its S2/S3 records (possibly empty), plus the candidate pairs that were scored.
- **Metric:** macro F0.5 over S1 entities. F0.5 weighs precision twice as much as recall, so a wrong link costs more than a missed one.

The noise is heavy:

- Only **10.7%** of true links have identical names and **14.3%** share no name word at all.
- Names carry legal-suffix swaps, abbreviations, typos, digit-for-letter noise (`P0lymers`), website names, `(ID: 12345)` tails and `X fka Y` forms.
- **23%** of Indian S2 names and **13%** of Indian S3 names are written word by word in an Indic script (`पायोनियर टेक` for `Pioneer Tech`).
- Some copies use an invented brand name (`Zetavera`) or an acronym (`HU` for `Heart Union`).

---

## 2. What the data showed

Exploratory analysis on 2.21M S1 and 10.3M S2+S3 training records, and on the unlabeled test set, gave five facts that shaped the whole design.

**1. Every record has at most one owner, and links never cross countries.**
0 of 7.64M training links attach a record to two S1s, and an S1 has 3.46 links on average. So the final decision assigns each S2/S3 record to at most one S1, and all retrieval runs inside one country.

**2. The test set has far more decoys than the training set.**
Test has 5.8 S2/S3 records per S1 against 4.7 in train, while the number of true copies per S1 stays ~3.46. I measured this from address-less records, which are almost always true copies. So **~40% of test records are distractors, against 26% in train**. A model tuned on train would link too many decoys.

**3. Decoys have a recognizable anatomy.** A distractor is built from a real S1 name by:
- adding a marker word ("Holdings": only 13% of such records are true copies; "Group", "Infratech", "Overseas" ~0%)
- moving it down the street with a nearby house number (`735 Elm St` → `748 Elm St`)
- swapping one business word at the same address

True-copy typos, in contrast, change digits at random.

**4. Some record types are almost always true copies.**

| Record type | Share of S2/S3 | True copies |
|---|---|---|
| No address | 3.3% | 97.7% |
| Single 2–5 letter name (acronym) | 0.5% | 98.8% |
| Invented brand name (no word appears in any S1 name of the country) | 5.6% | 95.6% |
| All others | 90.5% | 71.6% |

Decoys are always built from a real name, so for these records the only question is *which* S1 owns them.

**5. France appears only in test, with no labels.** It is 15% of test S1. French copies use department names instead of region names (Nord vs Hauts-de-France) and French marker words (Participations, Holding, Groupe, Développement). Label-free checks showed France was under-linked: 3.26 links per S1 against 3.39 in US/India, and only 48% of French acronym records linked against 97–98% elsewhere.

A sixth finding became my main tool for choosing between runs without spending submissions: **leaderboard loss ≈ 0.29 × the mean per-S1 uncertainty Σ p(1−p)** (`src/test_proxy.py`). It predicted every later leaderboard move.

---

## 3. Architecture

```mermaid
flowchart TD
    D[("S1, S2, S3 TSVs<br/>US · India · France")] --> N["Normalize<br/>transliteration · ASCII · de-leet<br/>legal forms · phonetic skeleton"]
    N --> BA["Blocking A: hashed TF-IDF top-K per country<br/>address 20 · name+address 30 · reverse 4"]
    N --> BB["Blocking B: bi-encoder kNN per country"]
    BA --> S1["Stage 1 LightGBM<br/>~70 pair features, distractor weight 1.9"]
    S1 --> PR["Prune: top 8 per S1 with p ≥ 0.001, or p ≥ 0.01"]
    PR --> CE["Two fine-tuned multilingual-e5-small<br/>cross-encoders (3M and 6M pairs)"]
    CE --> S2["Stage 2 LightGBM<br/>candidate-list, support and record-side features"]
    BB --> PB["Pipeline B: matcher, cross-encoders, stage 2"]
    S2 --> EN["Ensemble p = w·pA + (1−w)·pB<br/>w = 0.6 US/India, 0.65 France"]
    PB --> EN
    EN --> DE["Decision: exclusive assignment<br/>threshold + t_min, tuned for macro F0.5"]
    DE --> BR["Name-less record rule<br/>(precision-gated per country)"]
    BR --> O[("matching_results.tsv<br/>candidate_pairs.tsv")]
    EN -. "pseudo-labels for France" .-> FR["Self-training ×2 + co-training<br/>S1–S1 look-alikes as certain negatives"]
    FR -. "fine-tune both CEs, re-score France" .-> CE
```

The design has three ideas:

1. **Cheap recall first, expensive precision later.** Sparse TF-IDF and a small LightGBM cut 17.3 × 10¹² possible pairs down to ~5 per S1 before any transformer runs.
2. **Judge a pair in context.** A single pair rarely decides a match. Stage 2 looks at the S1's whole candidate list and at every S1 competing for the same record.
3. **Train for the test set, not the training set.** Distractor weighting, decoy-aware features and label-free adaptation for France all come from measuring how test differs from train.

I built two pipelines with different blocking and different models so that their errors differ, then averaged them:

- **Pipeline A** (`src/`): TF-IDF blocking, ~70 hand-made features, two `multilingual-e5-small` cross-encoders, candidate-list stage 2.
- **Pipeline B** (`src/pipeline_b/`): a fine-tuned MiniLM-L6 bi-encoder with GPU kNN blocking (24.6 candidates per S1, 99.5% pair recall), a MiniLM-L12 cross-encoder, a `bge-reranker-base` cross-encoder fine-tuned on 11.75M pairs, and its own stage 2 with cluster features.

The ensemble alone moved the leaderboard from 0.975 to 0.983756, more than any single-model change after the first cross-encoder.

---

## 4. Code walkthrough: what each block does and why

All paths are under `code/business_entity_resolution/src/`.

### 4.1 Normalization (`normalize.py`, `learn_translit.py`)

**Problem:** the same business is written as `Pioneer Tech Pvt Ltd`, `paayoniyr ttek praaivett limittedd` and `पायोनियर टेक`.

**Transliteration dictionary.** `learn_translit.py` learns a native-script → English word table from training links whose word counts agree (they agree in 100% of 551k such links). It has 1,347 words and covers 94.7% of native-script name words in test. It lifted blocking recall on Indic names from 88% to 97.5%.

**Phonetic skeleton.** After transliteration, spellings still differ. A consonant skeleton maps them to the same key:

```python
def skeleton(tok: str) -> str:
    """'pioneer'/'paayoniyr' -> 'pnr', 'limited'/'limittedd' -> 'lmtd', 'tech'/'ttek' -> 'tk'."""
    t = tok.replace("ph", "f").replace("ck", "k").replace("q", "k").replace("x", "ks")
    t = t.replace("c", "k").replace("z", "s").replace("w", "v")
    t = re.sub(r"([bdfgjklmnprstv])h", r"\1", t)          # drop aspirate h: th->t, sh->s
    t = re.sub(r"m(?=[pbkgtd])", "n", t)                   # anusvara: impex ~ inpeks
    t = t[0] + re.sub(r"[aeiouyh]", "", t[1:])
    return re.sub(r"(.)\1+", r"\1", t)
```

*Why:* vowels and doubled letters are where transliterations disagree; consonants are stable. Dropping the aspirate `h` and mapping `m` before a stop to `n` handles the two most common Hindi-to-Latin spelling variations.

**De-leet.** `P0lymers` → `polymers`, but `12th`, `a404` and `404a` stay as they are:

```python
def _deleet_token(tok: str) -> str:
    if not _MIXED.match(tok) or _ORDINAL.match(tok) or tok[0].isdigit():
        return tok
    if sum(ch.isalpha() for ch in tok) < 3:
        return tok
    return tok.translate(_LEET)
```

*Why:* a digit inside a word must not be read as a house number, because house numbers are the strongest signal against decoys (§4.3).

Legal forms and filler words (Inc, LLC, Pvt, Ltd, SARL, SAS, ...) are removed for the "core name", and their skeletons are removed too, so a transliterated `limittedd` is dropped as well.

### 4.2 Blocking (`blocking.py`, `vectorize.py`)

Three hashed TF-IDF retrieval passes run inside each country:

| Pass | Direction | Vector | Top K |
|---|---|---|---|
| Address | S1 → S2/S3 | address words + bigrams | 20 |
| Name + address | S1 → S2/S3 | name words, skeletons, char 4-grams, address | 30 |
| Reverse | S2/S3 → S1 | same as above | 4 |

The top-K sparse product uses `sparse_dot_topn`, chunked so 10M rows fit in memory:

```python
def topk(A, BT, k, chunk=100_000):
    # Imported here, not at module level: loading sparse_dot_topn's OpenMP runtime next to
    # LightGBM's in one process hangs/crashes (two OpenMP runtimes).
    from sparse_dot_topn import sp_matmul_topn
    A, BT = A.tocsr(), BT.tocsr()
    A.sort_indices(); BT.sort_indices()
    for s in range(0, A.shape[0], chunk):
        C = sp_matmul_topn(A[s:s + chunk], BT, top_n=k, threshold=0.05, ...).tocoo()
        ...
```

*Why three passes:* 14.3% of true links share no name word, so a name-only pass would miss them; the address pass finds them. The reverse pass gives each record a chance to find its owner even when that S1 has many similar neighbours and the record falls outside the S1's top 30.

*Result:* ~57 candidates per S1 and 98.5% pair recall on held-out train.

### 4.3 Stage 1: pair model (`features.py`, `train.py`)

LightGBM on ~70 features:

- **Name:** rapidfuzz ratio, token-set, token-sort, partial, Jaro-Winkler, space-free ratio, skeleton similarity, Levenshtein, TF-IDF cosines.
- **Address:** token ratios, overlap of words and numbers, ZIP/PIN agreement, **house-number distance and a "neighbour" flag (difference 1–20)**.
- **Word-swap likelihood:** how typical each extra or missing word is of a true copy vs a decoy.
- **Family counts:** how many records share the core name and first house number.
- **Context:** rank and gap within the S1's list, and the S1's rank among all S1s competing for the record.

**Word-swap likelihood** is learned from training pairs, on S1 entities used nowhere else:

```python
for a, b, lab in zip(n1, n2, y):
    A, B = set(a.split()), set(b.split())
    if lab:  pe.update(B - A); pm.update(A - B)     # extra / missing words in true links
    else:    ne.update(B - A); nm.update(A - B)     # ... in wrong candidates
...
stats[kind + ":" + tok] = log((pos[tok] + 1) / (neg[tok] + 1)) - base
```

*Why:* "+Holdings" means a decoy, "+Center" is harmless noise. String similarity treats both the same; a log-likelihood ratio per word tells them apart. Unknown words return `NaN`, not a penalty, so a French word absent from training is not punished.

**Distractor weighting** makes training look like test:

```python
def pair_weights(t_idx, y, dmask, w_distractor):
    """w_distractor for wrong pairs whose S2/S3 record is a distractor, 1 otherwise."""
    return np.where((y == 0) & dmask[t_idx], w_distractor, 1.0).astype(np.float32)
```

with `w_distractor = (0.40/0.60) / (0.26/0.74) ≈ 1.9`, the ratio of test to train distractor odds. The same weight is used when the decision threshold is tuned, so the threshold is chosen for a test-like decoy rate.

### 4.4 Pruning (`prune.py`)

```python
TOP_K, P_FLOOR, P_ANY = 8, 0.001, 0.01

def select(s1, p):
    rank, _, _ = group_rank(s1, np.asarray(p, dtype=np.float32))
    return ((rank < TOP_K) & (p >= P_FLOOR)) | (p >= P_ANY)
```

*Why:* the cross-encoders are the slow part. Stage 1 is cheap and already confident about most non-matches, so only ~5 pairs per S1 go forward, keeping 99.9% of the true links that blocking found. Rebuilding the final submission with pruning gave a byte-identical file.

### 4.5 Cross-encoders (`train_ce.py`, `score_ce.py`)

Two `intfloat/multilingual-e5-small` models (118M parameters, XLM-R tokenizer) read the raw `name | address` of both records together, `MAX_LEN = 128`:

- **CE v1:** 3M training pairs.
- **CE v2:** 6M pairs, with the 12 most similar wrong candidates of each S1 as hard negatives. Held-out log-loss 0.020.

*Why a cross-encoder:* it reads both records at once and can learn things hand-made features miss, such as `HU` ↔ `Heart Union` or a reordered address. *Why e5-small:* it is multilingual (Indic and French text), small enough to train on 6M pairs and score every pruned test pair on one 24 GB GPU in fp16, and MIT-licensed. *Why hard negatives:* random wrong pairs are easy; the decoys on the same street are what the model must learn to reject.

Both are trained only on stage-1 training S1s, so their scores on the stage-2 parts are honest out-of-sample inputs.

### 4.6 Stage 2: judging a pair in context (`stage2.py`)

A second LightGBM, trained on one held-out S1 part and evaluated on another, both unseen by stage 1 and the cross-encoders. Inputs:

- stage-1 probability and its list context (rank, best, second best, sum in the S1's list), and the same for each cross-encoder score
- **support features:** the candidate compared with the S1's top-3 other confident candidates (same house number? similar name and address?). True copies agree with each other; a neighbour decoy stands apart.
- **record-side features (US/India):** how clearly this S1 beats the next S1 competing for the same record (cosine margin, rank, near-ties). These lifted held-out F0.5 from 0.98659 to 0.9869.

In the v9 stage 2, the second cross-encoder carries most of the weight (feature importance: `ce_v2` 0.68, stage-1 `p` 0.25, `ce_mean` 0.05).

### 4.7 Ensemble and decision (`compare_ensemble.py`, `ensemble.py`, `decide.py`)

**Ensemble:** `p = w·p_A + (1−w)·p_B` on the union of pairs; a pair only one pipeline has keeps its own probability. `w = 0.6` for US/India. France has no labels, so its weight was chosen on the public leaderboard with US/India rows held identical: `w = 0.2 → 0.986453`, `0.5 → 0.986959`, **`0.65 → 0.987026`**.

**Exclusive assignment** uses fact 1 (one owner per record):

```python
def exclusive_best(s1, t, p):
    """True where the pair is the highest-probability S1 for its target record."""
    order = np.lexsort((-p, t))
    first = np.r_[True, t[order][1:] != t[order][:-1]]
    keep = np.zeros(len(t), dtype=bool)
    keep[order[first]] = True
    return keep
```

**Decision rule:** keep a pair if `p ≥ threshold`, or if it is the S1's best surviving candidate and `p ≥ t_min`:

```python
keep = (ok & (p >= thr)) | (is_top & (p >= t_min))
```

*Why `t_min`:* an S1 almost always has at least one copy (singletons are 5.6%), so its best candidate deserves a lower bar than the rest.

The rule was grid-searched together with an **expected-F0.5 maximizer (EFM)**. For each S1, EFM treats candidates as independent Bernoulli(p) and keeps the top-k with the highest expected F0.5, computed exactly with a dynamic program over "a hits among the top k" and "b true links outside the top k":

```python
tab[k, a, b] = 1.25 * a / (1.25 * a + 0.25 * b + (k - a))   # F0.5 with k predicted, a correct, b missed
...
exp_f = np.einsum("nka,nkb,kab->nk", pre, suf, tab, optimize=True)
best[s:s + chunk] = exp_f.argmax(axis=1)
```

A vectorized macro-F0.5 scorer runs ~1,200 rule evaluations in about 2 minutes. Tuning uses the 14,979 S1 held out in *both* pipelines, with distractor-weighted false positives.

### 4.8 France: adapting to a country with no labels (`france_pseudo.py`)

1. **Self-training (2 rounds).** Pseudo-labels on French test pairs where both pipelines agree (`p ≥ 0.97` positive, `p ≤ 0.03` negative). Plus 150k **S1–S1 look-alike pairs as certain negatives**: S1 is deduplicated, so two S1 records are never the same business. That is free, correct negative data in the new country.
2. **Co-training.** Agreement pairs teach a model little it does not know. So I add pairs where pipeline B is sure and pipeline A is not:

   ```python
   unsure = in_country & (q > 0.1) & (q < 0.9)
   co_pos = np.flatnonzero(unsure & (po_ >= POS_P) & other_best & (ours_best | (best_q[b] < 0.5)))
   ```

   A positive must be the record's best S1 under B and must not be contradicted by A. Leaderboard 0.985773 → 0.985961.
3. Both cross-encoders are fine-tuned on these labels and France is re-scored.

### 4.9 Name-less record rule (`brand_rule.py`)

Acronym and invented-brand records are 96–99% true copies, but their names match nothing. The rule links such a record to the only S1 candidate with the **same first house number** whose address cosine is ≥ 0.5 and beats the next such S1 by ≥ 0.2. On *all* training records of these types it is 98.5% precise.

It is applied per country only where it is safe:

```python
# Almost all rule errors sit among the records the ensemble left unlinked, so the rule's
# precision on the unlinked ones is about 1 - (1 - p_rule) / share_unlinked.
implied = 1 - (1 - p_rule) / max(r_unl, 1e-9)
ok = implied >= min_prec          # min_prec = 0.9
```

*Why the gate:* in US/India the ensemble already links 98–99% of these records, so the few left are the hard ones and the rule would mostly add errors; the gate skips them. In France it added **10,549 links** (e.g. `HU` → `Heart Union`, same house number and street).

---

## 5. Results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/leaderboard_progression_dark.png">
  <img alt="Public leaderboard macro F0.5 after each change, from 0.954 to 0.987026" src="docs/images/leaderboard_progression_light.png">
</picture>

| Version | Held-out macro F0.5 (common S1, distractor-weighted) | Leaderboard |
|---|---|---|
| v1: blocking + LightGBM | 0.9652 (own val) | 0.954 |
| v6: + cross-encoder in stage 2 | 0.9826 (own val) | 0.975 |
| Pipeline A alone (v9, two cross-encoders) | 0.98659 | – |
| Pipeline B alone (v4) | 0.9880 | – |
| Ensemble A + B | 0.98944 | 0.983756 |
| + France self-training | 0.98944 (France has no labels) | 0.985356 |
| + record-side stage 2, France round 2, name-less rule | 0.98968 | 0.985773 |
| + France co-training | 0.98968 (France has no labels) | 0.985961 |
| + stronger pipeline B (v6), ensemble re-tuned, stage-1 pruning | 0.98986 | 0.986959 |
| **+ France ensemble weight 0.65 (final)** | 0.98986 | **0.987026** |

Validation and leaderboard differ by ~0.0057 at the ensemble step, and that gap is mostly France: the label-free proxy fits `0.983 ≈ 0.85 × 0.989 (US/India) + 0.15 × 0.95 (France)`. That is why most of the later work targets France.

### Error analysis

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/error_breakdown_dark.png">
  <img alt="Share of remaining loss by error type: 68% true links below threshold, 15% link to another S1's record, 9% blocking misses, 7% links to distractors, 3% exclusivity" src="docs/images/error_breakdown_light.png">
</picture>

Oracle fixes on held-out US/India S1 (remaining loss 0.0106):

- **Missed matches dominate.** Most are **address-less records**: only 52% of their true links are found, against 99.5% for records with an address. When the name matches exactly one S1, that S1 is the owner 96% of the time and the model already links it. The rest are genuinely ambiguous: several S1s share the name and there is no address to decide.
- **Wrong merges** are neighbour businesses on the same street with a nearby house number and one swapped business word, and address-less records whose exact name belongs to several S1s.

---

## 6. What did not work

| Idea | Outcome | Why |
|---|---|---|
| LLM pair reranker (Qwen3-0.6B, fine-tuned on 340k pairs) | log-loss 0.72 vs 0.27 for the ensemble on uncertain pairs | It sees one pair at a time and lacks the candidate-list context that stage 2 has |
| LightGBM stacking of the two pipelines | −0.00018 | The plain weighted average scored higher |
| Hiding S1 "ghosts" during training | no leaderboard change | Ghost copies were the wrong kind of distractor |
| France-only probability shift | rejected | Hand-checked added pairs were ~60% correct, below the ~75% an extra link needs under F0.5 |
| More weight on pipeline B in France (w = 0.2) | 0.986453 vs 0.987026 | More French links cost precision |
| Separate ensemble weight for address-less records | no gain | |

---

## 7. Lessons

- **Measure the shift before modelling.** Validation gains that ignored the train/test shift did not move the leaderboard (v1 → v5). Counting address-less records revealed the 26% → 40% distractor shift, and every later gain came from acting on it.
- **A label-free proxy saves submissions.** Mean per-S1 uncertainty Σ p(1−p) tracked the leaderboard closely enough to rank runs offline.
- **Structure is free supervision.** "S1 is deduplicated" gave certain negatives in an unlabeled country; "one owner per record" gave exclusive assignment; "acronyms are almost always copies" gave a 98.5%-precise rule.
- **Gate rules with data, not hope.** The name-less rule helps France and would hurt US/India; computing its implied precision per country decides that automatically.

---

## 8. Repository layout

```
.
├── README.md
├── code/business_entity_resolution/
│   ├── README.md               exact commands, stage table, file roles
│   ├── requirements.txt
│   └── src/
│       ├── run_pipeline.py     end-to-end runner (numbered stages 0–38)
│       ├── normalize.py        transliteration, de-leet, legal forms, skeletons
│       ├── learn_translit.py   native-script word dictionary from training links
│       ├── preprocess.py       TSV → normalized parquet
│       ├── vectorize.py        hashed TF-IDF, tokenizers, row-wise cosine
│       ├── blocking.py         top-K retrieval per country
│       ├── features.py         ~70 pair features, word-swap statistics
│       ├── train.py, predict.py stage 1 + distractor weighting
│       ├── prune.py            candidate selection for the expensive models
│       ├── train_ce.py, score_ce.py   cross-encoders
│       ├── stage2.py           candidate-list, support and record-side model
│       ├── compare_ensemble.py, ensemble.py, decide.py   ensemble and decision rule
│       ├── france_pseudo.py    self-training and co-training labels
│       ├── merge_by_country.py, brand_rule.py   final assembly and name-less rule
│       ├── test_proxy.py, error_analysis.py, ...   diagnostics
│       ├── pipeline_b/         pipeline B: bi-encoder blocking, MiniLM-L12 + bge-reranker cross-encoders, stage 2
│       └── experiments/        earlier versions and ideas that did not make the final cut
└── docs/
    ├── Documentation.md        full methodology write-up
    ├── Octave_Methodology_form_answers.txt
    └── images/
```

The [v1.0 release](https://github.com/rohit92/Amazon-ML-Challenge-2026/releases/tag/v1.0) holds the submission package: the code plus the submitted output files `matching_results.tsv` and `candidate_pairs.tsv`.

---

## 9. Reproduce

```bash
cd code/business_entity_resolution
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Tested on Ubuntu, Python 3.13, 48 CPU cores, 125 GB RAM and one Quadro RTX 6000 (24 GB). Only the cross-encoder stages need a GPU.

Pipeline B has its own environment (Python 3.10, 4× RTX 3090): see [`src/pipeline_b/README.md`](code/business_entity_resolution/src/pipeline_b/README.md) and `run_all.sh`.

The challenge data is not included (it belongs to the organisers). Put it at `<project>/student_resource/dataset/{train,test}` or set `ER_DATA_DIR`. Then:

```bash
cd src
python run_pipeline.py --list          # prints the numbered stages
python run_pipeline.py ...             # see code/business_entity_resolution/README.md for the full order
```

The full ensemble alternates between pipeline A and pipeline B (B's probability exports feed A's France pseudo-labels and back). The exact command order is in [`code/business_entity_resolution/README.md`](code/business_entity_resolution/README.md).

---

## 10. Compliance and references

- **Models:** only MIT / Apache-2.0 models, all far below the 8B-parameter limit, run offline.
- **No external data:** no external databases, APIs, geocoding or internet data. The normalization word lists (legal forms, address abbreviations, state names, 20 French department → 3 region names) are small hand-written general knowledge. The transliteration dictionary and word-swap statistics are learned from the provided data.
- **Test data use:** the unlabeled test inputs were used only for pseudo-labels and structural statistics.

Ideas adopted from:

- Kaggle Foursquare Location Matching (2022) winning write-ups: multi-stage LightGBM + transformer.
- Li et al., *Deep Entity Matching with Pre-Trained Language Models* (Ditto), VLDB 2020.
- Blum & Mitchell, *Combining Labeled and Unlabeled Data with Co-Training*, COLT 1998.
- Ye et al., *Optimizing F-Measures: A Tale of Two Approaches*, ICML 2012.
- Dembczyński et al., *An Exact Algorithm for F-Measure Maximization*, NIPS 2011.
