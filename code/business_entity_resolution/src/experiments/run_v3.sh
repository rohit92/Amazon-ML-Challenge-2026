#!/usr/bin/env bash
# v3 pipeline run (after preprocess.py):
#   * blocking with addr + comb (S1 -> T) and rev (T -> S1) passes
#   * train universe with 20% of S1 hidden as "ghosts", so ~40% of S2/S3 records are unmatched
#     distractors, as in the test set (train 4.7 vs test 5.8 S2/S3 records per S1)
#   * bigger LightGBM, then the decision rule is tuned on held-out S1 entities
# Test blocking runs in parallel with train blocking + training. Stops at the first failure.
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$(cd ../../.. && pwd)"
LOG="$ROOT/logs"
mkdir -p "$LOG"
if [ -f "$ROOT/.venv/bin/activate" ]; then source "$ROOT/.venv/bin/activate"; fi

python blocking.py test --fwd addr:20,comb:30 > "$LOG/v3_block_test.log" 2>&1 &
TEST_PID=$!
python blocking.py train --fwd addr:20,comb:30 --drop-s1 0.2 > "$LOG/v3_block_train.log" 2>&1
python train.py > "$LOG/v3_train.log" 2>&1
wait "$TEST_PID"
python predict.py > "$LOG/v3_predict.log" 2>&1
cd "$ROOT/student_resource"
python3 utils/validate_submission.py --matching ../output/matching_results.tsv \
    --candidate ../output/candidate_pairs.tsv --test-dir dataset/test > "$LOG/v3_validate.log" 2>&1
echo "V3 DONE $(date)"
