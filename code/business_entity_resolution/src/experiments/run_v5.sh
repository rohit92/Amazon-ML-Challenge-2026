#!/usr/bin/env bash
# v5 run on top of the v3 candidates (no new blocking needed):
#   * stage 1 retrained with the new set-overlap + family features on 40% of S1
#   * stage 2 (candidate-list model) retrained on the new stage-1 probabilities
# Both results are validated and saved: submissions/v5_stage1 and submissions/v5.
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$(cd ../../.. && pwd)"
LOG="$ROOT/logs"
mkdir -p "$LOG"
if [ -f "$ROOT/.venv/bin/activate" ]; then source "$ROOT/.venv/bin/activate"; fi

validate() {
    (cd "$ROOT/student_resource" && python3 utils/validate_submission.py --matching ../output/matching_results.tsv \
        --candidate ../output/candidate_pairs.tsv --test-dir dataset/test)
}

# Stale stage-1 predictions from the previous model must not leak into this run.
rm -f "$ROOT/cache/valid_preds.parquet" "$ROOT/cache/part3_preds.parquet"

python train.py --train-frac 0.4 --valid-frac 0.1 > "$LOG/v5_train.log" 2>&1
python predict.py > "$LOG/v5_predict.log" 2>&1
validate > "$LOG/v5_stage1_validate.log" 2>&1
mkdir -p "$ROOT/submissions/v5_stage1"
cp "$ROOT/output/matching_results.tsv" "$ROOT/cache/decision.json" "$ROOT/cache/lgb_model.txt" "$ROOT/submissions/v5_stage1/"

python stage2.py > "$LOG/v5_stage2.log" 2>&1
python stage2.py --predict >> "$LOG/v5_stage2.log" 2>&1
validate > "$LOG/v5_validate.log" 2>&1
mkdir -p "$ROOT/submissions/v5"
cp "$ROOT/output/matching_results.tsv" "$ROOT/cache/stage2_decision.json" "$ROOT/cache/stage2_model.txt" \
    "$ROOT/cache/decision.json" "$ROOT/cache/lgb_model.txt" "$ROOT/submissions/v5/"
echo "V5 DONE $(date)"
