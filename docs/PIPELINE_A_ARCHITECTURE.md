# Pipeline A — Full Architecture (Amazon ML Challenge 2026, Business Entity Resolution)

This document covers our pipeline ("A"), the findings behind it, and how it is ensembled with
your pipeline ("B"). Code: `code/business_entity_resolution/src/`. All paths below are relative
to the project root, and `cache_v8/` is the run folder of the current best version.

---

## 0. Results so far

| Version | What changed | Held-out macro F0.5 | Leaderboard |
|---|---|---|---|
| v1 | TF-IDF blocking (addr + rev) + LightGBM | 0.9652 | 0.954 |
| v3 | 20% "ghost" S1 hidden in train + comb pass | 0.9662 (harder val) | 0.955 |
| v5 | + set-overlap / family features, stage 2 | 0.9739 | 0.952 |
| v6 | + cross-encoder as stage-2 feature | 0.9826 | **0.975** |
| v8 | + transliteration, de-leet, distractor weighting, word-swap + house-number features, no ghosts | stage 1 0.9807 (weighted) | – |
| v9 | v8 + second cross-encoder (CE v2) | 0.9866 (weighted) | – |
| ens_v8 | 0.5·A(v8) + 0.5·B(v4), expected-F0.5 rule | 0.98885 (weighted, common S1) | **0.983611** |
| ens_v9 | 0.6·A(v9) + 0.4·B(v4), threshold rule | 0.98944 (weighted, common S1) | **0.983756** |

"Weighted" F0.5 counts a wrong link to a distractor record 1.9 times (see §1). Common S1 =
14,979 S1 entities held out in both pipelines (our part 3 ∩ your `mva` fold).

---

## 1. Key data findings (drive every design choice)

1. **Exclusivity.** No S2/S3 record belongs to two S1 entities (0 of 7.64M train links), so every
   pipeline stage uses exclusive assignment: each S2/S3 record goes to at most one S1, the one
   with the highest probability.
2. **Country.** Links never cross countries (0 of 110k sampled). All blocking runs within each
   `country` label, treated as an open set (France becomes its own group automatically).
3. **Name noise.** Only 10.7% of links have identical names, and 14.3% share *no* name word
   (DBA names, website names like `maurewilliamscolombier.com`). Address-driven retrieval is
   therefore mandatory.
4. **Indic scripts.** 23% of Indian S2 names and 13% of Indian S3 names are in Indic scripts,
   and they are **word-by-word transliterations** of the English S1 name: the word count matches
   in 100% of the 551k such links. A dictionary learned from train (1,347 words) covers 94.7% of
   native-script name words in test. In addresses, only the state name is in native script.
5. **Test shift (the big one).**
   - Test has 5.8 S2/S3 records per S1, train 4.7, with the same ~3.4 predicted links per S1.
   - The share of records with an exact (core name + first house number) sibling drops from 32%
     to 28%, as expected if the extra records are loner look-alikes.
   - So ~40% of test S2/S3 records match no S1, versus 26% in train.
   - The uncertain test pairs are **neighbour look-alikes**: same street, a nearby house number
     (26 vs 38 Edgewater Dr), one business word swapped (Fetes→Collège, +Holdings). True-copy
     typos change digits arbitrarily (3247 vs 2937).
   - Fix: importance weight **1.9 = (0.40/0.60)/(0.26/0.74)** on wrong pairs whose record is a
     distractor (matches no S1), in training and in threshold tuning.
6. **Label-free leaderboard proxy.** Leaderboard loss (1 − F0.5) ≈ 0.29 × mean over S1 of
   Σ p(1−p) (the model's own uncertainty) on the TEST set. This held on validation and on test,
   and predicted v6 = 0.975 and ens ≈ 0.983. Script: `test_proxy.py`.
7. **France is the bottleneck now.** Test uncertainty per S1: France ≈ 0.17 in both pipelines,
   against US 0.054 / India 0.046 (A) and US 0.065 / India 0.066 (B). That fits leaderboard
   0.983 ≈ 0.85 × 0.989 (US/India) + 0.15 × 0.95 (France). France names are generic ("Nantes Club",
   "Lille Ecole"; 52% of S1 core names are duplicated), so matching is address-driven. French
   addresses have digit-for-letter noise ("VENE1", "CHEM1").
8. **No leakage.** IDs and file row order carry no signal (Spearman ≈ 0).

---

## 2. Normalization (`normalize.py`, `learn_translit.py`, `preprocess.py`)

- **Learned transliteration** (`learn_translit.py`). Align the Indic-script T name with the
  English S1 name word by word over training links, and keep the most frequent English spelling
  for each native word. It is applied before anything else, and unknown words fall through to
  unidecode.
- ASCII via unidecode; lowercase; `&` → `and`; websites reduced to their label; dotted acronyms
  joined (`l l c` → `llc`).
- **De-leet** (digit-for-letter noise). For letter-led tokens with ≥3 letters, map 0→o, 1→i, 3→e,
  4→a, 5→s, 7→t: `p0lymers` → `polymers`, `vene1` → `venei`. Ordinals and unit codes (`12th`,
  `a404`, `rz142`) stay as they are. Digits inside such words are **not** extracted as numbers.
- **Core name.** Legal forms and fillers are removed (inc, llc, ltd, pvt, private, sarl, sas,
  sasu, sci, eurl, de/du/la/le …), including their transliterated forms via skeleton matching.
- **Phonetic skeleton.** First letter + consonants, with aspirates and doubles collapsed:
  `pioneer` / `paayoniyr` → `pnr`, `limited` / `limittedd` → `lmtd`.
- **Address.** Native-script words (state) are dropped. Abbreviations are canonicalized
  (street→st, road→rd, avenue/av→ave, boulevard/bd→blvd, rue→r, allee→all, impasse→imp,
  chemin→ch, …), and US + Indian state names are mapped to codes.
- **addr_nums:** unique digit groups in order (the first one ≈ the house number).

---

## 3. Blocking (`blocking.py`, `vectorize.py`)

Everything runs inside each country label. Vectors are hashed TF-IDF (2^22 features, sublinear
TF, smooth IDF, terms with df > 0.5% pruned for speed), built in parallel.

- **Name tokens:** core-name words + `k_<skeleton>` words + `c_<char 4-gram>` of the space-free
  core name.
- **Address tokens:** words + adjacent word bigrams (`404_prathna` is far rarer than `404`).
- **comb:** name and address vectors concatenated (weights 0.6 / 0.4), L2-normalized.

Passes (sparse top-K product, `sparse_dot_topn`, 16 threads):

| Pass | Direction | K | Recall alone (5% US sample) |
|---|---|---|---|
| addr | S1 → S2∪S3 | 20 | 0.857 |
| comb | S1 → S2∪S3 | 30 | 0.890 |
| **rev** (comb) | S2∪S3 → S1 | 4 | **0.954** (only 9 candidates/S1) |
| name | S1 → T | 20 | 0.649 (adds nothing; dropped) |
| rev_name | T → S1 | 2 | adds nothing (tested in v8) |

- Union: ~57 candidates per S1, pair recall 98.5% (Indic-script names 97.5%, empty-address
  records 87.5%).
- Your bi-encoder blocking is better: 24.6 candidates per S1, recall 99.5%. The **reverse
  direction** is the key idea in both.
- v3–v7 hid 20% of train S1 as "ghosts" to imitate the test's missing owners. It did **not**
  help on the leaderboard: ghost copies are the wrong kind of distractor. v8+ has no ghosts and
  uses weighting instead.

---

## 4. Stage 1 (`features.py`, `train.py`) — LightGBM pair classifier, ~72 features

Split by S1 (never by pair), using u = `rng(42).random(n_S1)` over the train_s1 row order:
- part 0 (u < 0.4): stage-1 training
- part 1 (0.4–0.5): stage-1 validation = stage-2 training
- part 3 (0.5–0.6): stage-2 evaluation / ensemble tuning
- rest (≥ 0.6): used only for the word-swap statistics

Features:
- **TF-IDF cosines:** name, address, comb; `bits` = which blocking passes found the pair.
- **Name** (core names): rapidfuzz ratio, token_set, token_sort, partial, Jaro-Winkler,
  space-free ratio (website names), full-name ratio, exact-core flag, skeleton ratio / token_set,
  Levenshtein distance.
- **Address:** ratio, token_set, partial; word overlap (common, extra, missing, Jaccard).
- **Numbers:** token_set of digit groups, first/last number equal, overlap counts (common,
  S1-only, T-only, Jaccard), PIN/ZIP (5/6-digit) agreement, Levenshtein of first numbers.
- **House-number distance (v8):** |a−b|, relative difference, "neighbour" flag (1 ≤ |a−b| ≤ 20),
  same digit length.
- **Word-swap likelihood (v8, top features):** for each word that is EXTRA in the T name or
  MISSING from it, the log-likelihood ratio true link vs wrong candidate. It is learned on the
  u ≥ 0.6 S1 rows (86k words), and the features are min / max / sum. Unknown words give NaN,
  not a penalty, so French words are neutral.
- **Family counts** (relative to the country average): number of S2/S3 records sharing the
  exact core name + first number, the core name, or the address; the same counts for the S1's
  keys; S1 name duplicates.
- **Context:**
  - rank and gap of the pair's cosine within the S1's list (comb / name / addr); list size
  - **reverse rank:** the S1's rank among all S1s competing for the same record (`rrank_comb` is
    the strongest single feature); reverse gap and size
- Lengths, empty-address flag, native-script flag, S3 flag.

Training:
- LightGBM binary, lr 0.1, 255 leaves, min_data 200, feature/bagging fraction 0.8, up to
  3000 rounds with early stopping.
- Sample weight 1.9 on wrong pairs whose record is a distractor.
- Run: 62.7M pairs of features, best iteration ~1000, 45 min on 46 cores.

---

## 5. Cross-encoders (`train_ce.py`, `score_ce.py`)

- **Model:** `intfloat/multilingual-e5-small` (MIT, 118M parameters, XLM-R tokenizer, so it
  covers Indic scripts and French) + a single-logit classification head, fp16 on one RTX 6000.
- **Input:** the RAW texts `"{name} | {address}"` of S1 and T as a sentence pair, max 128 tokens.
- **Training pairs:** part-0 S1 only, so the scores are honest out-of-sample stage-2 features.
  - CE v1: 1.5M true + 1.5M negatives (80% hard = top-8 by cosine within the S1, 20% random),
    1 epoch, lr 5e-5, batch 128. Held-out log-loss 0.0244.
  - CE v2: 3M true + 3M negatives (hard = top-12), 1 epoch. Held-out log-loss **0.0198**,
    accuracy 99.26%. Training took 93 min.
- **Scoring:** per S1, its top-8 stage-1 candidates with p ≥ 0.001, plus any pair with
  p ≥ 0.01. That is ~9% of candidates and covers 99.89% of true links among candidates.
  Unscored pairs = NaN. Test: ~9M pairs, ~40 min.

---

## 6. Stage 2 (`stage2.py`) — LightGBM over each S1's candidate list

- Trained on part-1 pairs (stage-1 out-of-sample p), with early stopping on a 20% S1 slice of
  part 1, and evaluated + decision-tuned on part 3.
- Weighted like stage 1 (1.9 on distractor negatives).
- lr 0.05, 63 leaves.

Features:
- **p-context:** stage-1 p, its rank in the S1's list, best / second-best / other-best p, sum of
  p (≈ number of true links), count ≥ 0.5, p/best, best−p, list size.
- **For each cross-encoder** (`ce`, `ce_v2`): score, rank, best, other-best, score/best,
  best−score, plus `ce_mean`.
- **Agreement with the S1's best other candidate:** address / name token_set, number token_set,
  first-number equality.
- **Support** (`ER_S2_SUPPORT=1`): vs the top-3 other candidates with p ≥ 0.5, the count,
  address/name similarity max/mean, number of them sharing this record's house number, and the
  share of them that agree with the S1's house number. It got **~0 importance** in v9 (the
  cross-encoder already captures it).
- Record flags: empty address, native script, S3.

v9 importance: ce_v2 0.68, p 0.25, ce_mean 0.05. Part-3 weighted F0.5: stage 1 0.9807 → stage 2
0.9866.

---

## 7. Decision rule (`decide.py`)

`tune()` grid-searches, on held-out S1 with distractor-weighted macro F0.5:
- exclusive assignment on/off
- threshold `thr` (0.40–0.90)
- `t_min`: an S1 with nothing ≥ thr still gets its best candidate if p ≥ t_min (your `t_top`)
- `alpha`: relative cut p ≥ alpha·best
- **Expected-F0.5 maximization (EFM):** per S1, candidates are treated as independent
  Bernoulli(p), and we choose the top-k (k = 0…12) with the highest expected F0.5. Exact
  dynamic programming over (hits in top-k, true links outside), with a temperature on the
  logits and an expected number of links the blocking missed. References: Ye et al. ICML 2012;
  Dembczyński et al. NIPS 2011.

A fast vectorized macro-F0.5 scorer makes ~1,200 rule evaluations take ~2 minutes.

---

## 8. Ensemble with pipeline B (`compare_ensemble.py`, `ensemble.py`)

- **Tuning set:** S1 held out in both pipelines (our part 3 ∩ your `mva`) = 14,979 S1.
- p = w·p_A + (1−w)·p_B on the **union** of candidate pairs; a pair that only one pipeline has
  keeps that pipeline's p. Then the full `tune()` search per w.
- ens_v8: w = 0.5, EFM (temperature 0.65, miss 0.03), 0.98885 weighted → LB 0.983611.
- ens_v9: w = 0.6, threshold 0.625 + t_min 0.5, 0.98944 weighted → LB 0.983756.
- The validation → leaderboard gap (~0.0057) is mostly France, which is absent from validation.
- `candidate_pairs.tsv` = union of both candidate sets.

---

## 9. France self-training (running now: `france_pseudo.py`, `run_ens_fr.sh`)

- **Pseudo-labels** come from TEST France pairs where both pipelines agree: positive if both
  p ≥ 0.97 and the pair is kept; negative if our p ≤ 0.03 among the S1's top-8 by cosine AND
  yours ≤ 0.03 (or absent). This gave 747k positives / 1.15M negatives, sampled 150k + 150k →
  `cache_v8/pseudo_fr.parquet` (s1_id, t_id, y, raw texts a/b).
- Fine-tune CE v2 on these + 150k/150k original pairs (lr 2e-5, 1 epoch) → `ce_model_v2_fr`.
  Re-score only France pairs, re-run stage-2 prediction with those scores (US/India unchanged),
  re-ensemble.
- An earlier single-pipeline test (v6fr) cut our France test uncertainty from 0.167 to 0.094.
  It has not been checked on the leaderboard yet.
- **Ask for pipeline B:** do the same with your MiniLM-L12 cross-encoder, starting from your
  weights. Re-score France pairs only, re-run your stage 2, and export `v4fr_test_final.tsv.gz`
  (same columns as `v4_test_final`, all pairs).

---

## 10. What did NOT help (so you can skip it)

- Ghost S1 hiding (v3–v7): no leaderboard change.
- Name-only passes (S1→T name, T→S1 name): zero recall gain on top of addr + comb + rev.
- Stage-2 support features: ~0 importance once a strong cross-encoder is present.
- EFM vs threshold: roughly equal; EFM won only in ens_v8.
- Validation-only improvements while ignoring the test shift: v1→v5 moved validation +0.009
  and the leaderboard 0.

---

## 11. Run order and costs (48 cores, 125 GB RAM, RTX 6000)

```
learn_translit.py                                 ~2 min
preprocess.py train test                          ~4 min
blocking.py test  --fwd addr:20,comb:30 --k-rev 4 ~35 min   (parallel with train)
blocking.py train --fwd addr:20,comb:30 --k-rev 4 ~45 min
train.py --train-frac 0.4 --valid-frac 0.1 --w-distractor 1.9   (ER_REL_FAMILY=1)  ~45 min
predict.py                                        ~40 min
stage2.py --prep                                  ~15 min
train_ce.py (CE v1) / --n-pos 3e6 --n-neg 3e6 --hard-k 12 --out ce_model_v2   55 / 95 min GPU
score_ce.py [--model ce_model_v2 --suffix _v2]    ~40-55 min GPU
stage2.py ; stage2.py --predict  (ER_CE_SUFFIXES=",_v2")   ~25 min
compare_ensemble.py <B val final> ; ensemble.py <B test final>   ~5 + 15 min
```

Environment switches:
- `ER_WORK_DIR` / `ER_OUT_DIR`: run folders
- `ER_REL_FAMILY=1`: v8 feature set
- `ER_CE_SUFFIXES=",_v2"`: which cross-encoders stage 2 uses
- `ER_S2_SUPPORT=1`: support features

---

## 12. Open ideas (for the last day)

1. **France:** self-training on both cross-encoders (in progress); per-country ensemble weight;
   a hand-written French department ↔ region map and street-type variants
   (quai, cours, fbg, ste) in normalization.
2. **Better blocking for A:** adopt your bi-encoder candidates (the union already does this in
   the ensemble).
3. Stacking instead of averaging, i.e. both p's as features in one stage-2 model. This needs
   pipeline B's predictions on our part-1 S1 set.
