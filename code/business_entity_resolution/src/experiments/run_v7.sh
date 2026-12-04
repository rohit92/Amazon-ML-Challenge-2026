#!/usr/bin/env bash
# v7 = full pipeline + learned transliteration of Indic-script names (learn_translit.py).
# Runs in its own folders (cache_v7/, output_v7/) so it can run next to other runs; start it
# with `nice` so those keep priority. Reuses the cross-encoder trained by train_ce.py (same
# seed-based S1 split, so the cross-encoder never saw the stage-2 / validation S1 entities).
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$(cd ../../.. && pwd)"
export ER_WORK_DIR="$ROOT/cache_v7" ER_OUT_DIR="$ROOT/output_v7"
LOG="$ROOT/logs"
mkdir -p "$LOG" "$ER_WORK_DIR" "$ER_OUT_DIR"
if [ -f "$ROOT/.venv/bin/activate" ]; then source "$ROOT/.venv/bin/activate"; fi

validate() {
    (cd "$ROOT/student_resource" && python3 utils/validate_submission.py --matching "$ER_OUT_DIR/matching_results.tsv" \
        --candidate "$ER_OUT_DIR/candidate_pairs.tsv" --test-dir dataset/test)
}

python learn_translit.py > "$LOG/v7_translit.log" 2>&1
python preprocess.py train test > "$LOG/v7_preprocess.log" 2>&1
python blocking.py test --fwd addr:20,comb:30 > "$LOG/v7_block_test.log" 2>&1 &
TEST_PID=$!
python blocking.py train --fwd addr:20,comb:30 --drop-s1 0.2 > "$LOG/v7_block_train.log" 2>&1
python train.py --train-frac 0.4 --valid-frac 0.1 > "$LOG/v7_train.log" 2>&1
wait "$TEST_PID"
python predict.py > "$LOG/v7_predict.log" 2>&1
validate > "$LOG/v7_stage1_validate.log" 2>&1
mkdir -p "$ROOT/submissions/v7_stage1"
cp "$ER_OUT_DIR/matching_results.tsv" "$ER_WORK_DIR/decision.json" "$ER_WORK_DIR/lgb_model.txt" "$ROOT/submissions/v7_stage1/"

python stage2.py --prep > "$LOG/v7_stage2.log" 2>&1
until [ -f "$ROOT/cache/ce_model/config.json" ]; do sleep 60; done
ln -sfn "$ROOT/cache/ce_model" "$ER_WORK_DIR/ce_model"
python score_ce.py > "$LOG/v7_score_ce.log" 2>&1
python stage2.py >> "$LOG/v7_stage2.log" 2>&1
python stage2.py --predict >> "$LOG/v7_stage2.log" 2>&1
validate > "$LOG/v7_validate.log" 2>&1
mkdir -p "$ROOT/submissions/v7"
cp "$ER_OUT_DIR/matching_results.tsv" "$ER_WORK_DIR/stage2_decision.json" "$ER_WORK_DIR/stage2_model.txt" \
    "$ER_WORK_DIR/translit.json" "$ROOT/submissions/v7/"
echo "V7 DONE $(date)"
