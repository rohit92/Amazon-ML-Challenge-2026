# Pipeline B: Business Entity Resolution (Amazon ML Challenge 2026, team Octave)

Final model = **v6**: bi-encoder blocking -> stage-1 LightGBM -> stage-2 LightGBM with two
cross-encoders (MiniLM-L12 and multilingual bge-reranker-base trained incl. France adaptation)
and the France department -> region address fix. Exports per-pair probabilities for the ensemble.

## Environment
- Python 3.10, 4x RTX 3090 (driver 515 / CUDA 11.7), CentOS 7.
- `pip install --only-binary=:all: -r requirements.txt` (exact environment: `requirements_frozen.txt`).
- Pretrained models (see `MODELS.md`), download once, then run offline:
```bash
python -c "from huggingface_hub import snapshot_download as d; [d(m) for m in ['sentence-transformers/all-MiniLM-L6-v2','sentence-transformers/all-MiniLM-L12-v2','BAAI/bge-reranker-base']]"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
```

## Inputs
- `dataset/train/*.tsv`, `dataset/test/*.tsv` (challenge data).
- From pipeline A: `pseudo_fr_r2.parquet` (made by pipeline A's `france_pseudo.py`: France test
  pairs on which both France-adapted pipelines agree, plus France S1-S1 look-alike negatives).
  Converted to ids + labels once:
```bash
python -c "import pandas as pd; d=pd.read_parquet('pseudo_fr_r2.parquet')[['s1_id','t_id','y']]; d['y']=d.y.astype(int); d.to_csv('pseudo_fr_r2_ids.tsv.gz',sep='\t',index=False)"
```

## Run (from `student_resource/`, the folder with `dataset/` and `utils/`)
```bash
export BER_DATA=dataset BER_WORK=/dev/shm/ber_work BER_OUT=output   # WORK needs ~15 GB
export OMP_NUM_THREADS=20 PYTHONUNBUFFERED=1
S=code/business_entity_resolution/src/pipeline_b/src
python $S/s1_prep.py                                    # data: normalise, transliteration dictionaries, S1 folds enc/mtr/mva
python $S/s2_biencoder.py                               # bi-encoder (MiniLM-L6) on the enc fold
python $S/s3_block.py --split train                     # blocking + recall report
python $S/s3_block.py --split test
python $S/s4_features.py                                # 62 stage-1 features (mtr + mva pairs)
python $S/s5_train_matcher.py --rounds 500 --lr 0.1 --leaves 127   # stage 1 LightGBM (mtr)
python $S/s6_predict.py                                 # stage-1 test scoring, candidate_pairs.tsv, re-score set
python $S/s9_cross_encoder.py                           # CE1: MiniLM-L12 cross-encoder (mtr), scores re-score sets
python $S/s8_stage2.py                                  # v4 stage 2 (reference model; val_final.npz)
python $S/s14_ce2_train.py --all --pseudo pseudo_fr_r2_ids.tsv.gz   # CE2: bge-reranker-base, all mtr pairs + France adaptation
python $S/s15_stage2_v6.py --ce1-fr crossenc --out-dir ensemble_v6  # v6 stage 2 + France address fix + exports
python utils/validate_submission.py --matching output_v6/matching_results.tsv \
       --candidate output_v6/candidate_pairs.tsv --test-dir dataset/test
python $S/check_exports.py ensemble_v6 v4_s1_folds.tsv  # sanity checks + md5
```
Runtimes (4x3090): s1 10 min, s2 15, s3 40 per split, s4 6, s5 10, s6 22, s9 30, s8 10,
**s14 ~4 h** (11.75M pairs), s15 ~1.3 h.

Outputs: `ensemble_v6/v6_test_final.tsv.gz` (source1_entity_id, candidate_entity_id, p_final: all
42.6M candidate pairs), `ensemble_v6/v6_val_final.tsv.gz` (s1_id, t_id, p_final, label: all
candidate pairs of the 150k held-out mva S1, out-of-fold), `ensemble_v6/decision.json`,
`output_v6/` (a submission file from pipeline B alone).

Scripts s10-s13 are France experiments from earlier rounds (v4fr exports, address-fix-only
variant, augmentation round); s14/s15 reuse their helper functions but they are not run for v6.

## Data use
No external data, APIs, geocoding or internet lookups. Only the provided TSVs, pipeline A's
pseudo-labels (derived from the provided test records), and the pretrained models in MODELS.md.
Small hand-written normalisation tables in `common.py` (street/state abbreviations, ~12 Indian
city renames, ~20 French department -> region names) are text cleaning.
