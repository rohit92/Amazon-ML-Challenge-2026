#!/usr/bin/env bash
# v6 = v5 + cross-encoder. Run after run_v5.sh and train_ce.py have finished:
#   score_ce.py  -> cross-encoder scores for stage-1-uncertain pairs (part 1, part 3, test; GPU)
#   stage2.py    -> stage 2 retrained with the cross-encoder features, then applied to test
# Result is validated and saved to submissions/v6.
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$(cd ../../.. && pwd)"
LOG="$ROOT/logs"
mkdir -p "$LOG"
if [ -f "$ROOT/.venv/bin/activate" ]; then source "$ROOT/.venv/bin/activate"; fi
for f in cache/valid_preds.parquet cache/part3_preds.parquet cache/test_probs.npy cache/ce_model/config.json; do
    [ -f "$ROOT/$f" ] || { echo "missing $ROOT/$f - finish run_v5.sh / train_ce.py first"; exit 1; }
done

python score_ce.py > "$LOG/v6_score_ce.log" 2>&1
python stage2.py > "$LOG/v6_stage2.log" 2>&1
python stage2.py --predict >> "$LOG/v6_stage2.log" 2>&1
(cd "$ROOT/student_resource" && python3 utils/validate_submission.py --matching ../output/matching_results.tsv \
    --candidate ../output/candidate_pairs.tsv --test-dir dataset/test) > "$LOG/v6_validate.log" 2>&1
mkdir -p "$ROOT/submissions/v6"
cp "$ROOT/output/matching_results.tsv" "$ROOT/cache/stage2_decision.json" "$ROOT/cache/stage2_model.txt" \
    "$ROOT/submissions/v6/"
echo "V6 DONE $(date)"
