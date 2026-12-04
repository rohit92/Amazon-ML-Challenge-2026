#!/usr/bin/env bash
# v8 = final pipeline, in its own folders (cache_v8/, output_v8/):
#   * learned transliteration of Indic-script names + digit-for-letter repair ("P0lymers", "VENE1")
#   * blocking without ghost S1s (test distractors are look-alikes of existing S1s, not copies of
#     missing ones) + a name-only reverse pass for S2/S3 records without address
#   * distractor importance weighting (x1.9) in training and in the tuned decision rule
#   * family features relative to the country average (generic French names)
#   * stage 2 with the cross-encoder trained by train_ce.py; decision rule threshold vs expected-F0.5
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$(cd ../../.. && pwd)"
export ER_WORK_DIR="$ROOT/cache_v8" ER_OUT_DIR="$ROOT/output_v8" ER_REL_FAMILY=1
LOG="$ROOT/logs"
mkdir -p "$LOG" "$ER_WORK_DIR" "$ER_OUT_DIR"
if [ -f "$ROOT/.venv/bin/activate" ]; then source "$ROOT/.venv/bin/activate"; fi

validate() {
    (cd "$ROOT/student_resource" && python3 utils/validate_submission.py --matching "$ER_OUT_DIR/matching_results.tsv" \
        --candidate "$ER_OUT_DIR/candidate_pairs.tsv" --test-dir dataset/test)
}
BLOCK="--fwd addr:20,comb:30 --k-rev 4 --k-rev-name 2"

python learn_translit.py > "$LOG/v8_translit.log" 2>&1
python preprocess.py train test > "$LOG/v8_preprocess.log" 2>&1
python blocking.py test $BLOCK > "$LOG/v8_block_test.log" 2>&1 &
TEST_PID=$!
python blocking.py train $BLOCK > "$LOG/v8_block_train.log" 2>&1
python train.py --train-frac 0.4 --valid-frac 0.1 --w-distractor 1.9 > "$LOG/v8_train.log" 2>&1
wait "$TEST_PID"
python predict.py > "$LOG/v8_predict.log" 2>&1
validate > "$LOG/v8_stage1_validate.log" 2>&1
mkdir -p "$ROOT/submissions/v8_stage1"
cp "$ER_OUT_DIR/matching_results.tsv" "$ER_WORK_DIR/decision.json" "$ER_WORK_DIR/lgb_model.txt" "$ROOT/submissions/v8_stage1/"

python stage2.py --prep > "$LOG/v8_stage2.log" 2>&1
until [ -f "$ROOT/cache/ce_model/config.json" ]; do sleep 60; done
ln -sfn "$ROOT/cache/ce_model" "$ER_WORK_DIR/ce_model"
python score_ce.py > "$LOG/v8_score_ce.log" 2>&1
python stage2.py >> "$LOG/v8_stage2.log" 2>&1
python stage2.py --predict >> "$LOG/v8_stage2.log" 2>&1
validate > "$LOG/v8_validate.log" 2>&1
mkdir -p "$ROOT/submissions/v8"
cp "$ER_OUT_DIR/matching_results.tsv" "$ER_WORK_DIR/stage2_decision.json" "$ER_WORK_DIR/stage2_model.txt" \
    "$ER_WORK_DIR/translit.json" "$ROOT/submissions/v8/"
echo "V8 DONE $(date)"
