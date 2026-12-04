# Business Entity Resolution: Amazon ML Challenge 2026 (team Octave)

This code links every Source-1 business record to its matching Source-2 / Source-3 records.

**Pipeline A (this folder):**
1. Sparse TF-IDF blocking.
2. A LightGBM pair classifier.
3. Two fine-tuned multilingual cross-encoders.
4. A second-stage LightGBM over each S1's candidate list and each record's competing S1s.

**Final output:** pipeline A is ensembled at probability level with **pipeline B** (code in the v1.0 release package, `src/pipeline_b/`), then adapted to the unlabeled country (France) with label-free self-training and co-training.

- **Data:** only the provided TSV files. The code makes no external lookups.
- **Pretrained models:** `intfloat/multilingual-e5-small` (MIT, 118M parameters) for pipeline A, and MiniLM models (Apache-2.0) for pipeline B. They are loaded from the local Hugging Face cache.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Test environment:** Ubuntu, Python 3.13, 48 CPU cores, 125 GB RAM, one Quadro RTX 6000 (24 GB, fp16).

**GPU:** only the cross-encoder stages (`train_ce.py`, `score_ce.py`) need it; everything else runs on CPU. They need `torch` (CUDA build), `transformers`, and the `intfloat/multilingual-e5-small` weights in `~/.cache/huggingface/hub`. The scripts set `HF_HUB_OFFLINE=1`.

## Data location

**Defaults** (`<project>` is the folder that contains `code/`):

| What | Where |
|---|---|
| Challenge data | `<project>/student_resource/dataset/{train,test}` |
| Intermediate files | `<project>/cache` |
| Final files | `<project>/output` |

To override:

```bash
export ER_DATA_DIR=/path/to/dataset     # contains train/ and test/
export ER_WORK_DIR=/path/to/cache
export ER_OUT_DIR=/path/to/output
```

## Reproduce end-to-end

The two pipelines exchange files (B's probability exports ↔ A's French pseudo-labels), so they run in the order below.
`<project>` is the folder that contains `code/` and `student_resource/`. Pipeline B runs from `student_resource/` with its own
environment (`src/pipeline_b/README.md`, `src/pipeline_b/requirements.txt`); pipeline A runs from `code/business_entity_resolution/src/`.

```bash
export ER_WORK_DIR=<project>/cache_v8      # pipeline A's intermediate files (run_final.sh / run_frw.sh use the same folder)
BX=<project>/student_resource              # pipeline B writes ensemble_v4/ and ensemble_v6/ here
S=code/business_entity_resolution/src/pipeline_b/src
```

**1. Pipeline B, base model (v4 exports).**

```bash
cd <project>/student_resource
python $S/s1_prep.py && python $S/s2_biencoder.py
python $S/s3_block.py --split train && python $S/s3_block.py --split test
python $S/s4_features.py && python $S/s5_train_matcher.py --rounds 500 --lr 0.1 --leaves 127 && python $S/s6_predict.py
python $S/s9_cross_encoder.py && python $S/s8_stage2.py
python $S/s10_export.py                     # -> ensemble_v4/v4_val_final.tsv.gz, ensemble_v4/v4_test_final.tsv.gz
```

**2. Pipeline A, stages 0–14** (up to the France round-1 pseudo-labels).

```bash
cd <project>/code/business_entity_resolution/src
A="--b-val $BX/ensemble_v4/v4_val_final.tsv.gz --b-test $BX/ensemble_v4/v4_test_final.tsv.gz --b-test-fr $BX/ensemble_v4/v4fr_test_final.tsv.gz --cotrain"
python run_pipeline.py $A --to-stage 14     # -> $ER_WORK_DIR/pseudo_fr.parquet (v4fr is first read at stage 20)
```

**3. Pipeline B, France round 1 (v4fr export).**

```bash
cd <project>/student_resource
python -c "import pandas as pd; d=pd.read_parquet('$ER_WORK_DIR/pseudo_fr.parquet')[['s1_id','t_id','y']]; d['y']=d.y.astype(int); d.to_csv('pseudo_fr_ids.tsv.gz',sep='\t',index=False)"
python $S/s11_france_ce.py --pseudo pseudo_fr_ids.tsv.gz    # -> ensemble_v4/v4fr_test_final.tsv.gz
```

**4. Pipeline A, stages 15–20** (France round 1, round-2 pseudo-labels).

```bash
cd <project>/code/business_entity_resolution/src
python run_pipeline.py $A --from-stage 15 --to-stage 20     # -> $ER_WORK_DIR/pseudo_fr_r2.parquet
```

**5. Pipeline B, final model (v6 exports).**

```bash
cd <project>/student_resource
python -c "import pandas as pd; d=pd.read_parquet('$ER_WORK_DIR/pseudo_fr_r2.parquet')[['s1_id','t_id','y']]; d['y']=d.y.astype(int); d.to_csv('pseudo_fr_r2_ids.tsv.gz',sep='\t',index=False)"
python $S/s14_ce2_train.py --all --pseudo pseudo_fr_r2_ids.tsv.gz
python $S/s15_stage2_v6.py --ce1-fr crossenc --out-dir ensemble_v6   # -> ensemble_v6/v6_val_final.tsv.gz, ensemble_v6/v6_test_final.tsv.gz
```

**6. Pipeline A, stages 21–38** (France round 2, co-training, record-side stage 2, ensembles, name-less rule).

```bash
cd <project>/code/business_entity_resolution/src
python run_pipeline.py --b-val $BX/ensemble_v6/v6_val_final.tsv.gz --b-test $BX/ensemble_v4/v4_test_final.tsv.gz \
    --b-test-fr $BX/ensemble_v4/v4fr_test_final.tsv.gz --b-test-fr-final $BX/ensemble_v6/v6_test_final.tsv.gz \
    --cotrain --from-stage 21
python run_pipeline.py ... --list           # prints the numbered stages
```

**7. Final ensemble with B's v6 exports and the France weight.**

```bash
bash run_final.sh $BX/ensemble_v6/v6_test_final.tsv.gz $BX/ensemble_v6/v6_val_final.tsv.gz
    # re-tunes the ensemble weight and decision rule on the S1 held out in both pipelines (v6 validation);
    # US/India -> <project>/output_ens_us_final_ts_nb/
B_TEST=$BX/ensemble_v6/v6_test_final.tsv.gz bash run_frw.sh 0.65
    # France with w_ours = 0.65 -> <project>/output_frw065/{matching_results.tsv, candidate_pairs.tsv} = output/ of this package
```

France has no labels, so its ensemble weight was chosen on the public leaderboard (France-only changes, US/India rows identical): w_ours 0.2 → 0.986453, 0.5 → 0.986959, **0.65 → 0.987026** (final).

Notes:
- Seeds are fixed, but GPU training (cross-encoders) can differ slightly across GPUs and driver versions.
- Without the `B_TEST` variable, `run_frw.sh` reads `<project>/teammate_files/last_files/v6_test_final.tsv.gz`.

**Candidate set.** Blocking gives ~59 candidates per S1. The stage-1 LightGBM prunes them (`prune.py`: per S1, the top 8 with p ≥ 0.001, plus any p ≥ 0.01). The cross-encoders, stage 2 and the ensemble score only that selection plus pipeline B's candidates, **25.1 per S1** in `candidate_pairs.tsv`.

Stage numbers as printed by `run_pipeline.py ... --cotrain --list`:

| Stages | Step | What it does |
|---|---|---|
| 0 | `learn_translit.py` | Native-script → English word dictionary learned from training matches (प्राइवेट → private) |
| 1 | `preprocess.py train test` | Reads the TSVs (TAB separated). Normalizes names and addresses: transliteration, ASCII, de-leet, legal-form removal, abbreviations, phonetic skeleton, house numbers |
| 2–3 | `blocking.py test/train` | Top-K sparse TF-IDF retrieval inside each country: address (top 20) and name+address (top 30) passes S1 → S2/S3, plus a reverse name+address pass S2/S3 → S1 (top 4) |
| 4 | `train.py` | Stage-1 LightGBM on ~70 pair features. Distractor importance weight 1.9 (test-shaped); word-swap likelihoods learned on unused S1s |
| 5 | `predict.py` | Stage-1 probabilities for all test candidates (they decide the pruning in `prune.py`) |
| 6 | `stage2.py --prep` | Stage-1 predictions for a further held-out S1 set (part 3) |
| 7–10 | `train_ce.py`, `score_ce.py` | Two multilingual-e5-small cross-encoders: 3M pairs, and 6M pairs with hard negatives (GPU) |
| 11–12 | `stage2.py`, `stage2.py --predict` | Stage 2 over each S1's candidate list (stage-1 p context, both cross-encoders, support features), evaluated on part 3. At test time it scores only the stage-1 selection |
| 13 | `compare_ensemble.py` | Ensemble weight + decision rule tuned on the S1 held out in both pipelines |
| 14–31 | `france_pseudo.py`, `train_ce.py`, `score_ce.py`, `stage2.py` | France (no training labels): 2 rounds of self-training (14–25) and a co-training round (26–31). Pseudo-labels where A and B agree, plus look-alike S1–S1 pairs as certain negatives (S1 is deduplicated); co-training adds pairs where B is sure and A is not. Both cross-encoders are fine-tuned and France is re-scored |
| 32 | `ensemble.py` | France ensemble with B's France-adapted export |
| 33–36 | `stage2.py` (`ER_S2_TSIDE=1`), `compare_ensemble.py`, `ensemble.py` | Stage 2 with record-side features (how clearly the S1 stands out among all S1s competing for the record), its ensemble weight/rule, and the test ensemble |
| 37 | `merge_by_country.py` | Countries without training labels (France) come from the France ensemble, the others from the record-side ensemble. A match never crosses countries |
| 38 | `brand_rule.py --hn-first` | Acronym / invented-brand records (96–99% true copies in train) are linked to the only S1 with the same house number and a clearly best address. Precision-gated per country. Writes `output/matching_results.tsv` and `output/candidate_pairs.tsv` |

Validate before submitting (from `student_resource/`):

```bash
python3 utils/validate_submission.py --matching ../output/matching_results.tsv \
    --candidate ../output/candidate_pairs.tsv --test-dir dataset/test
```

## Source files

| File | Role |
|---|---|
| `config.py` | Paths and constants (overridable with environment variables) |
| `normalize.py` | Text normalization (transliteration, de-leet, legal forms, address abbreviations, skeletons) |
| `learn_translit.py` | Native-script word dictionary, learned from training matches |
| `preprocess.py` | TSV → normalized parquet (multiprocessing) |
| `vectorize.py` | Parallel hashed TF-IDF, name/address tokenizers, row-wise cosine |
| `blocking.py` | Candidate generation |
| `prune.py` | Stage-1 pruning: the pairs the matching models score |
| `run_final.sh` | Rebuilds the final ensemble from saved artefacts (best validated stage 2, France co-training, pipeline B's export) |
| `run_frw.sh` | France-only ensemble weight (and optional threshold) variant of the final ensemble; `bash run_frw.sh 0.65` gives the final submission |
| `features.py` | Pair features, family counts, word-swap statistics |
| `train.py` | Stage-1 training and decision tuning |
| `decide.py` | Exclusive assignment, thresholds, expected-F0.5 maximizer, fast macro-F0.5 grid search, TSV writer |
| `predict.py` | Stage-1 test inference |
| `stage2.py` | Stage-2 model (candidate-list, cross-encoder, support and record-side features) |
| `train_ce.py`, `score_ce.py` | Cross-encoder training (also on pseudo-labels) and scoring |
| `compare_ensemble.py`, `ensemble.py` | Ensemble weight / rule tuning and test ensemble |
| `france_pseudo.py` | Pseudo-labels for the unlabeled country (agreement, co-training, S1–S1 negatives) |
| `merge_by_country.py` | Combines two outputs by S1 country |
| `brand_rule.py`, `type_check.py` | Record types that are almost always true copies, and the precision-gated address rule |
| `evaluate.py` | Local macro F0.5 and blocking recall |
| `run_pipeline.py` | End-to-end runner |
| `empty_check.py` | Address-less record helpers (used by `brand_rule.py`) |
| `test_proxy.py`, `error_analysis.py`, `country_check.py`, `marker_check.py`, `pipe_compare.py`, `compare_outputs.py`, `diff_outputs.py` | Diagnostics used for the analysis in the documentation (not needed to reproduce) |
| `pipeline_b/` | Pipeline B: in the v1.0 release package (its own README, `run_all.sh` and `src/`) |
| `experiments/` | Earlier experiments and older pipeline versions, not part of the final pipeline. Kept for transparency and meant to be run from `src/`: Qwen3 pair reranker (`llm_rerank.py`, `train_llm.py`), stacking, third cross-encoder, twin features, France variants, v3–v9 run scripts, extra error-analysis helpers |
