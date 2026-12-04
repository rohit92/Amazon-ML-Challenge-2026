#!/usr/bin/env bash
# After run_tside.sh: same _ts stage 2, but the ensemble also tunes a separate weight for pairs whose
# S2/S3 record has no address (pipeline B scores those low as well, so a plain average can hide
# the improvement). Also re-runs empty_check.py on the _ts version. Result: submissions/ens_tse
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$(cd ../../.. && pwd)"
export ER_WORK_DIR="$ROOT/cache_v8" ER_REL_FAMILY=1 ER_CE_SUFFIXES=",_v2" ER_S2_SUPPORT=1
LOG="$ROOT/logs/tside_w.log"
B_VAL="$ROOT/pipeline_b_exports/v4_val_final.tsv.gz"
B_TEST="${1:-$ROOT/pipeline_b_exports/v4fr_test_final.tsv.gz}"
if [ -f "$ROOT/.venv/bin/activate" ]; then source "$ROOT/.venv/bin/activate"; fi

python compare_ensemble.py "$B_VAL" --ours part3_stage2_ts.parquet --col q --out ensemble_decision_tse.json \
    --empty-w > "$LOG" 2>&1
python ensemble.py "$B_TEST" --their-col p_final --decision ensemble_decision_tse.json \
    --ours-probs test_probs_stage2_ts_r2.npy --out-dir output_ens_tse >> "$LOG" 2>&1
python empty_check.py "$B_VAL" "$B_TEST" --ours part3_stage2_ts.parquet --decision ensemble_decision_tse.json \
    --ours-probs test_probs_stage2_ts_r2.npy >> "$LOG" 2>&1
(cd "$ROOT/student_resource" && python3 utils/validate_submission.py --matching ../output_ens_tse/matching_results.tsv \
    --candidate ../output_ens_tse/candidate_pairs.tsv --test-dir dataset/test) >> "$LOG" 2>&1
mkdir -p "$ROOT/submissions/ens_tse"
cp "$ROOT/output_ens_tse/matching_results.tsv" "$ROOT/submissions/ens_tse/"
echo "TSE DONE $(date)" >> "$LOG"
