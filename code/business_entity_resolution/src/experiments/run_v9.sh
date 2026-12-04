#!/usr/bin/env bash
# v9 = v8 + second cross-encoder (ce_model_v2: 2x data, harder negatives) + stage-2 support features.
# Waits for v8 (same cache_v8 folder) and for ce_model_v2 to be saved, then:
#   score_ce.py with ce_model_v2 -> ce_*_v2.npy (part 1, part 3, test)
#   stage2.py with both cross-encoders (ER_CE_SUFFIXES) and support features (ER_S2_SUPPORT)
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$(cd ../../.. && pwd)"
export ER_WORK_DIR="$ROOT/cache_v8" ER_OUT_DIR="$ROOT/output_v9" ER_REL_FAMILY=1
LOG="$ROOT/logs"
mkdir -p "$LOG" "$ER_OUT_DIR"
if [ -f "$ROOT/.venv/bin/activate" ]; then source "$ROOT/.venv/bin/activate"; fi

until grep -q "V8 DONE" "$LOG/v8_resume.log" 2>/dev/null; do sleep 30; done
until [ -f "$ER_WORK_DIR/ce_model_v2/tokenizer_config.json" ]; do sleep 30; done
sleep 30

python score_ce.py --model ce_model_v2 --suffix _v2 > "$LOG/v9_score_ce.log" 2>&1
export ER_CE_SUFFIXES=",_v2" ER_S2_SUPPORT=1
python stage2.py > "$LOG/v9_stage2.log" 2>&1
python stage2.py --predict >> "$LOG/v9_stage2.log" 2>&1
(cd "$ROOT/student_resource" && python3 utils/validate_submission.py --matching "$ER_OUT_DIR/matching_results.tsv" \
    --candidate "$ER_OUT_DIR/candidate_pairs.tsv" --test-dir dataset/test) > "$LOG/v9_validate.log" 2>&1
mkdir -p "$ROOT/submissions/v9"
cp "$ER_OUT_DIR/matching_results.tsv" "$ER_WORK_DIR/stage2_decision.json" "$ER_WORK_DIR/stage2_model.txt" \
    "$ER_WORK_DIR/test_probs_stage2.npy" "$ROOT/submissions/v9/"
echo "V9 DONE $(date)"
