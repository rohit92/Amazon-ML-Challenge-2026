# ML Challenge 2026: Business Entity Resolution, Solution Documentation

**Team Name:** Octave  
**Built by:** Rohit Raj (IIIT Allahabad), designed and implemented end to end  
**Submission Date:** 27 September 2026

---

## 1. Executive Summary
I link every Source-1 (S1) business to its Source-2/3 records with two pipelines that use different blocking and different models, and average their probabilities.

**Each pipeline has four parts:**
1. High-recall blocking.
2. A LightGBM pair model.
3. A fine-tuned multilingual cross-encoder.
4. A second-stage LightGBM that looks at each S1's whole candidate list, and at each record's competing S1s.

A decision rule tuned for macro F0.5 then assigns every S2/S3 record to at most one S1.

**What moved the score came from studying how the test set differs from training:**
- It has ~40% look-alike distractors instead of 26%.
- It has a third country, France, with no labels.

**My answers to those differences:**
- Distractor-aware weighting and features (house-number distance, word-swap likelihoods).
- A learned transliteration dictionary for Indic scripts.
- Label-free self-training and co-training of the cross-encoders on French test pairs.
- A data-gated rule that links name-less French records (acronyms, invented brand names) by their exact address.

Leaderboard progression: 0.954 → 0.975 (cross-encoder) → 0.9836 (two-pipeline ensemble) → 0.9854 (France self-training) → 0.98577 (record-side stage 2, France round 2, name-less rule) → 0.98596 (France co-training) → 0.98696 (pipeline B v6: second cross-encoder, French address fix) → **0.98703** (France ensemble weight 0.65).

---

## 2. Methodology

### 2.1 Problem Analysis
EDA on 2.21M S1 and 10.3M S2+S3 training records, and on the unlabeled test set (1.73M S1, 9.97M S2+S3).

**Structure**
- **One owner per record.** No S2/S3 record belongs to two S1 entities (0 of 7.64M links), so each S2/S3 record is assigned to at most one S1. An S1 has 3.46 links on average (the same in US and India). Singletons are 5.6%.
- **Links never cross countries.** `country` is treated as an open set: blocking runs inside each label, and France (test only) becomes its own group without special-casing.

**Noise**
- **Names are very noisy.** Only 10.7% of links have identical names, and 14.3% share no name word. The noise includes:
  - legal-suffix swaps, abbreviations, typos
  - digit-for-letter noise (P0lymers)
  - website names, "(ID: 12345)" tails, "X fka Y"
  - invented brand names (e.g. "Zetavera") and acronyms ("HU" for "Heart Union")

  An address-driven retrieval pass is therefore required.
- **Indic scripts.** 23% of Indian S2 names and 13% of Indian S3 names are word-by-word transliterations of the English name (word counts agree in 100% of 551k such links). In addresses only the state name is in native script.

**Distractors**
- **Distractor anatomy (from train labels).** A look-alike distractor is:
  - an S1 name plus a marker word ("Holdings": only 13% of such records are true copies; "Group", "Infratech", "Overseas", location words ~0%)
  - on the same street with a slightly shifted house number (735 → 748 Elm St)
  - or a name with one business word swapped at the same address

  True-copy typos change digits arbitrarily.
- **Record types that are almost always true copies.** Share of S2/S3 → share that are true copies:

  | Type | Share | True copies |
  |---|---|---|
  | Address-less records | 3.3% | 97.7% |
  | Single-token 2–5 letter names (acronyms) | 0.5% | 98.8% |
  | "Brand" names (no word occurs in any S1 name of the country) | 5.6% | 95.6% |
  | All others | 90.5% | 71.6% |

  Distractors are always built from a real name, so for these records the only question is *which* S1 owns them.

**Train/test shift**
- **The main finding.** Test has 5.8 S2/S3 records per S1 against 4.7 in train, while the number of true copies per S1 stays ~3.46. I estimate this from the count of address-less records, which are almost all true copies. So ~40% of test records are distractors, against 26% in train.
- **France.** Present only in test (15% of S1), with no labels. Its copies use department names instead of region names (Nord vs Hauts-de-France) and French distractor markers (Participations, Holding, Distribution, International, Groupe, Développement). My label-free checks showed France was under-linked:
  - 3.26 links per S1, against 3.39 in US/India
  - only 48% of French acronym records linked, against 97–98% in US/India
- **Label-free leaderboard proxy.** On validation and test, leaderboard loss ≈ 0.29 × the mean per-S1 uncertainty Σp(1−p). I used it to rank runs without spending submissions.

### 2.2 Solution Strategy
**Approach Type:** Blocking + two-stage LightGBM + cross-encoders, two independent pipelines ensembled at probability level, with collective (per-S1 and per-record) second-stage features.  
**Core Innovation:**
- Test-shift-aware training and threshold tuning (distractor importance weighting).
- Features that separate neighbour look-alikes from true copies.
- A learned transliteration dictionary.
- Label-free adaptation to an unseen country: self-training, co-training, and S1–S1 certain negatives.
- A data-gated address rule for name-less records.

---

## 3. Candidate Generation (Blocking)

**Pipeline A**
- **Normalization.**
  - A transliteration dictionary for native-script words, learned from the training links (1,347 words; covers 94.7% of native-script name words in test). Then ASCII (unidecode).
  - Repair of digit-for-letter noise (digits inside words are not taken as house numbers).
  - Removal of legal forms and filler words (Inc, LLC, Pvt, Ltd, SARL, SAS, EURL, …).
  - Canonical address words (street/st, rue/r, boulevard/blvd, …) and state names.
  - A phonetic consonant skeleton per word ("Pioneer Tech" = "पायोनियर टेक" → "pnr tk").
- **Retrieval.** Hashed TF-IDF inside each country, with a sparse top-K product:
  - address words + bigrams, S1 → S2/S3, top 20
  - name (words, skeletons, char 4-grams) + address, S1 → S2/S3, top 30
  - the same combined vector in the **reverse** direction, S2/S3 → S1, top 4

  This gives ~57 candidates per S1 and 98.5% pair recall on held-out train. The transliteration dictionary lifted recall for Indic-script names from 88% to 97.5%.

**Pipeline B**
- A fine-tuned MiniLM-L6 bi-encoder (Apache-2.0) on normalized `name | address`, with exact GPU kNN per country. Each S1 takes its top 8 S2 and top 8 S3; each S2/S3 record takes its top 3 S1s.
- 24.6 candidates per S1, pair recall 99.5% (514,712 / 517,340 true pairs on validation).

**Stage-1 pruning (pipeline A).** A cheap LightGBM (stage 1, §4) scores A's ~59 blocking candidates. Only the pairs it is not sure are non-matches go on to the expensive matching models (cross-encoders, stage 2, ensemble):
- per S1, its top 8 candidates with stage-1 p ≥ 0.001, plus any pair with p ≥ 0.01 (`prune.py`)
- ~5 pairs per S1, keeping 99.9% of the true links among the candidates
- every other pair counts as a non-match

**Candidate set scored by the matching models (`candidate_pairs.tsv`).** A's stage-1 selection ∪ all of pipeline B's candidates ∪ the pairs the name-less record rule compares.
- **25.1 candidates per S1** (43.5M pairs on test), against 75.4 per S1 in the raw blocking union and 17.3 × 10¹² possible pairs.
- Recall of the union on held-out train is ~99.7%.
- Pruning changed no final match: the rebuilt submission file is byte-identical.

---

## 4. Matching Model

**Stage 1 (LightGBM, pipeline A), ~70 features**
- **Name:** rapidfuzz ratio, token-set, token-sort, partial, Jaro-Winkler, space-free ratio; skeleton similarity; Levenshtein; TF-IDF cosines.
- **Address:**
  - token-set and partial ratios
  - set overlap of address words and of numbers (common, extra, missing, Jaccard)
  - ZIP/PIN agreement
  - **house-number numeric distance** and a "neighbour" flag (difference 1–20)
- **Word-swap likelihood.** A log-likelihood ratio (true link vs look-alike) for each word that is *extra* in the S2/S3 name or *missing* from it. It is learned on S1 entities used nowhere else: "+Holdings" signals a look-alike, "+Center" is noise. Unknown words are left missing, not penalized.
- **Family counts:** how many records share the core name + first number, normalized per country.
- **Context:** rank and gap within the S1's list, and the S1's rank among all S1s competing for the record.
- **Distractor importance weighting.** Wrong pairs whose record matches no S1 get weight 1.9 = (0.40/0.60)/(0.26/0.74), the test/train odds of distractors. The same weight is used when tuning the decision rule.

**Cross-encoders**
- Two `intfloat/multilingual-e5-small` models (MIT, 118M parameters) read the raw `name | address` of both records.
  - v1: 3M training pairs.
  - v2: 6M training pairs with the 12 most similar wrong candidates as hard negatives. Held-out log-loss 0.020.
- Both are trained on stage-1 training S1s only.
- They score every pair stage 1 is not sure about (top 8 per S1 or p ≥ 0.01), which covers 99.9% of true links among the candidates.

**Stage 2 (LightGBM).** Trained on one held-out S1 part and evaluated on another, both unseen by stage 1 and the cross-encoders. Its inputs:
- The stage-1 probability and the S1-list context: rank, best, second-best and sum of probabilities in the list. The same statistics for each cross-encoder score.
- **Support features:** the candidate compared with the S1's top-3 other confident candidates (same house number, name/address similarity). True copies agree with each other; a neighbour look-alike stands apart.
- **Record-side features (US/India).** Over the full candidate set, how clearly this S1 stands out among all S1s competing for the record: name/combined cosine margin over the record's next S1, rank, number of near-ties. These lifted held-out F0.5 from 0.98659 to 0.9869.

**Pipeline B (final version v6)** has the same two-stage design:
- **CE1:** a MiniLM-L12 cross-encoder (Apache-2.0).
- **CE2:** `BAAI/bge-reranker-base` (MIT, 278M), fine-tuned for one epoch on 11.75M pairs. These are B's training-fold US/India candidates, plus French pairs:
  - France pseudo-labels where both pipelines agree
  - S1–S1 look-alike negatives
  - one synthetic noisy copy and one look-alike per French S1
- **Stage 2:** re-scores the pairs with stage-1 p ≥ 0.01 (4.5 per S1), with `clu_*` cluster features.
- **French addresses:** a small hand-written list maps the French department names used by S2/S3 to the region names S1 uses (e.g. Nord → Hauts-de-France). It has 20 departments and 3 regions, like the US/Indian state lists.
- **Validation F0.5 (US/India):** 0.98834 (v4) → 0.98918 (v6).

**Ensemble and decision**
- p = w·p_A + (1−w)·p_B on the union of pairs. A pair only one pipeline has keeps its probability.
  - **Final (with B v6):** w = 0.6 for US/India (record-side stage 2) and 0.65 for France.
  - France has no labels, so its weight was chosen on the public leaderboard (France-only changes, US/India rows identical): w = 0.2 → 0.986453, 0.5 → 0.986959, 0.65 → 0.987026 (`run_frw.sh 0.65`).
  - **Earlier (with B v4):** w = 0.75 and 0.6.
- Then **exclusive assignment**: each S2/S3 record goes to its most probable S1.
- Then a threshold and an "accept the S1's best candidate above t_min" rule. It was chosen by grid search, together with an expected-F0.5 maximizer, on the 14,979 S1 held out in *both* pipelines.
- The objective is macro F0.5 with distractor-weighted false positives.
- Because a match never crosses countries, the final file takes US/India rows from the record-side ensemble and France rows from the France-adapted ensemble.

**France: label-free adaptation.** Only the provided test inputs are used; no test labels exist.
1. **Self-training (2 rounds).** Pseudo-labels on French test pairs where both pipelines agree (p ≥ 0.97 → positive, p ≤ 0.03 → negative). I added 150k **S1–S1 look-alike pairs as certain negatives**: S1 is deduplicated, so two S1 records are never the same business. Both cross-encoders are fine-tuned on these and French pairs are re-scored.
2. **Co-training.** I added pairs where pipeline B is sure and pipeline A is not (0.1 < p < 0.9). A positive must be the record's best S1 under B and not contradicted by pipeline A. Agreement-only pseudo-labels teach little that the model does not already know. Adopted: leaderboard 0.985773 → 0.985961.
3. **Name-less record rule** (house-number-first address match):
   - **Records:** acronym or brand-name records of any country.
   - **Candidates:** only S1 candidates with the same first house number.
   - **Choice:** the best address cosine (≥ 0.5) that beats the next such S1 by ≥ 0.2.
   - **Train precision:** 98.5% on *all* train records of these types, with every S1 competing.
   - **Gate:** the rule only adds links to records the ensemble left unlinked, and only where its estimated precision on them, 1 − (1 − 0.985)/share_unlinked, is ≥ 0.9.

   The gate is computed from the data, per country label. In US/India the ensemble already links 98–99% of these records, so the rule adds nothing there (validated: the few extra links there are the rule's own errors). In France it added 10,549 links (e.g. "HU" → "Heart Union", same house number and street).

**Model type:** LightGBM (MIT) + fine-tuned cross-encoders: multilingual-e5-small (MIT, 118M), MiniLM-L12 (Apache-2.0, 33M) and bge-reranker-base (MIT, 278M); bi-encoder MiniLM-L6 (Apache-2.0, 23M). All well under 8B parameters.  
**Threshold selection method:** grid search on held-out S1 entities (exclusivity × threshold × t_min × relative cut, plus expected-F0.5 maximization with temperature), maximizing distractor-weighted macro F0.5.

---

## 5. Results & Error Analysis

| Version | Held-out macro F0.5 (common S1, distractor-weighted) | Leaderboard |
|---|---|---|
| v1: blocking + LightGBM | 0.9652 (own val) | 0.954 |
| v6: + cross-encoder in stage 2 | 0.9826 (own val) | 0.975 |
| Pipeline A alone (v9, two cross-encoders) | 0.98659 | – |
| Pipeline B alone (v4) | 0.9880 | – |
| Pipeline B alone (v6, B's own validation fold) | 0.98918 | – |
| Ensemble A+B | 0.98944 | 0.983756 |
| + France self-training (both pipelines) | 0.98944 (France has no labels) | 0.985356 |
| + record-side stage 2 (US/India), France round 2, name-less rule | 0.98968 | 0.985773 |
| + France co-training | 0.98968 (France has no labels) | 0.985961 |
| + pipeline B v6 (ensemble re-tuned: w = 0.6 US/India, 0.5 France), stage-1 pruning | 0.98986 | 0.986959 |
| + France ensemble weight 0.65 (final submission) | 0.98986 (France has no labels) | **0.987026** |

**Error analysis on held-out S1 (US/India).** The remaining loss is 0.0106. Oracle fixes attribute it as follows:

| Error type | Share of loss |
|---|---|
| True links below the threshold | 68% |
| Links to a record of another S1 | 15% |
| Blocking misses | 9% |
| Links to distractors | 7% |
| Exclusivity | 3% |

- **Common false positives (wrong merges):**
  - neighbour businesses on the same street with a nearby house number and one swapped business word
  - address-less records whose exact name belongs to several S1 businesses
- **Common false negatives (missed matches):**
  - **address-less records**: only 52% of their true links are found, against 99.5% for records with an address. When the normalized name matches exactly one S1, that S1 is the owner 96% of the time and the model already links those. The rest are genuinely ambiguous: several S1 share the name and there is no address to decide.
  - DBA / website names combined with house-number typos

**Tried without gain (kept out of the final pipeline):**
- hiding S1 "ghosts" during training
- LightGBM stacking of the two pipelines (−0.00018)
- a separate ensemble weight for address-less records
- **an LLM pair reranker:** Qwen3-0.6B (Apache-2.0) fine-tuned on 340k pairs and applied to uncertain pairs. Log-loss on those pairs was 0.72, against 0.27 for the ensemble, because a model that sees one pair at a time lacks the candidate-list context.
- a unique-name rule for address-less records (already satisfied)
- a France-only probability shift: eyeballed added pairs were ~60% correct, below the ~75% an extra link needs under F0.5
- more weight on pipeline B in France (w = 0.2: 0.986453). More French links scored lower, as with the probability shift

**Lessons.**
- Validation gains that ignored the test shift did not move the leaderboard (v1 → v5).
- The per-S1 uncertainty proxy predicted every later leaderboard move.
- For the unlabeled country, label-free structural checks guided every change: links per S1, and the link rates of record types that are almost always true copies.

---

## 6. Conclusion
The best results came from measuring *how* the test set differs from training, then attacking each difference:
- test-shaped weighting and features that tell neighbours from copies
- cross-encoders
- a second pipeline for ensemble diversity
- for the unseen country, label-free self-/co-training and a precision-gated address rule for name-less records

Every change was validated on held-out S1 entities where labels exist, or on label-free structural statistics where they do not.

---

## Appendix

### A. Code Artefacts
`code/business_entity_resolution/`:
- `src/run_pipeline.py`: end-to-end entry point for pipeline A and the final ensemble; the stages are listed in its docstring.
- `src/` also holds each stage: `learn_translit.py`, `preprocess.py`, `blocking.py`, `train.py`, `predict.py`, `train_ce.py`, `score_ce.py`, `stage2.py`, `compare_ensemble.py`, `ensemble.py`, `france_pseudo.py`, `merge_by_country.py`, `brand_rule.py`.
- `src/pipeline_b/`: pipeline B (its own README and `run_all.sh`).
- `src/experiments/`: earlier experiments, not part of the final pipeline.

`README.md` lists the exact commands in order.

### B. Compliance
- **Models:** only MIT / Apache-2.0 models (multilingual-e5-small, MiniLM-L6/L12, bge-reranker-base, LightGBM; Qwen3-0.6B was tested and not used), all ≤ 8B parameters, run offline.
- **No external data:** no external databases, APIs, geocoding or internet data.
  - The normalization word lists are general domain knowledge written by hand: legal forms, address abbreviations, US/Indian state names, and in pipeline B 12 former → current Indian city names (e.g. Bombay → Mumbai) and 20 French department → 3 region names. No city-to-state, postal or gazetteer tables are used.
  - The transliteration dictionary, word-swap statistics and French marker observations were learned from the provided data.
- **Test data use:** the unlabeled test inputs were used for pseudo-labels (self-training / co-training) and structural statistics, with no labels involved.

### C. References
- Kaggle Foursquare Location Matching (2022) winning write-ups (multi-stage LightGBM + transformer + graph post-processing).
- Li et al., *Ditto*, VLDB 2020.
- Blum & Mitchell, *Combining labeled and unlabeled data with co-training*, COLT 1998.
- Ye et al., *Optimizing F-measures*, ICML 2012.
- Dembczyński et al., *An Exact Algorithm for F-Measure Maximization*, NIPS 2011.

Only ideas were adopted from these; no external data was used.
