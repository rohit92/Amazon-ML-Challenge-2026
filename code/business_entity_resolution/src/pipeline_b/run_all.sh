#!/usr/bin/env bash
# End-to-end v4 pipeline. Run from student_resource/:  bash code/business_entity_resolution/src/pipeline_b/run_all.sh
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
export BER_DATA="${BER_DATA:-dataset}" BER_WORK="${BER_WORK:-work}" BER_OUT="${BER_OUT:-output}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-20}" PYTHONUNBUFFERED=1
PY="${PY:-python}"
mkdir -p logs
$PY "$HERE/src/s1_prep.py"                 2>&1 | tee logs/s1_prep.log
$PY "$HERE/src/s2_biencoder.py"            2>&1 | tee logs/s2_biencoder.log
$PY "$HERE/src/s3_block.py" --split train  2>&1 | tee logs/s3_block_train.log
$PY "$HERE/src/s3_block.py" --split test   2>&1 | tee logs/s3_block_test.log
$PY "$HERE/src/s4_features.py"             2>&1 | tee logs/s4_features.log
$PY "$HERE/src/s5_train_matcher.py" --rounds 500 --lr 0.1 --leaves 127 2>&1 | tee logs/s5_train.log
$PY "$HERE/src/s7_error_analysis.py"       2>&1 | tee logs/s7_error_analysis.log
$PY "$HERE/src/s6_predict.py"              2>&1 | tee logs/s6_predict.log
$PY "$HERE/src/s9_cross_encoder.py"        2>&1 | tee logs/s9_cross_encoder.log
$PY "$HERE/src/s8_stage2.py"               2>&1 | tee logs/s8_stage2.log
$PY "$HERE/src/s14_ce2_train.py" --all --pseudo pseudo_fr_r2_ids.tsv.gz 2>&1 | tee logs/s14.log
$PY "$HERE/src/s15_stage2_v6.py" --ce1-fr crossenc --out-dir ensemble_v6 2>&1 | tee logs/s15.log
$PY utils/validate_submission.py --matching output_v6/matching_results.tsv \
    --candidate output_v6/candidate_pairs.tsv --test-dir "$BER_DATA/test"
