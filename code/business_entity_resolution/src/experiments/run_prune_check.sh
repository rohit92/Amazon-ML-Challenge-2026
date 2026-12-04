#!/usr/bin/env bash
# Rebuild the current best submission (ens_mix_co_hn, LB 0.985961) with the stage-1 pruning
# (prune.py: pipeline A's matching models only score its stage-1 selection) and check that
# matching_results.tsv is byte-identical while candidate_pairs.tsv shrinks.
# Result: output_mix_co_hn_p (+ "MATCHING IDENTICAL" / "MATCHING DIFFERS" in logs/prune_check.log)
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$(cd ../../.. && pwd)"
export ER_WORK_DIR="$ROOT/cache_v8" ER_REL_FAMILY=1 ER_S2_SUPPORT=1
LOG="$ROOT/logs/prune_check.log"
B_TEST="$ROOT/pipeline_b_exports/v4fr_test_final.tsv.gz"
if [ -f "$ROOT/.venv/bin/activate" ]; then source "$ROOT/.venv/bin/activate"; fi

python ensemble.py "$B_TEST" --decision ensemble_decision_ts.json --ours-probs test_probs_stage2_ts_r2.npy \
    --out-dir output_ens_ts_p > "$LOG" 2>&1
python ensemble.py "$B_TEST" --decision ensemble_decision.json --ours-probs test_probs_stage2_co.npy \
    --out-dir output_ens_co_p >> "$LOG" 2>&1
python merge_by_country.py output_ens_ts_p output_ens_co_p --b-countries auto --out-dir output_mix_co_p >> "$LOG" 2>&1
python brand_rule.py test --base-out output_mix_co_p --out-dir output_mix_co_hn_p --a 0.5 --m 0.2 --hn-first >> "$LOG" 2>&1
(cd "$ROOT/student_resource" && python3 utils/validate_submission.py --matching ../output_mix_co_hn_p/matching_results.tsv \
    --candidate ../output_mix_co_hn_p/candidate_pairs.tsv --test-dir dataset/test) >> "$LOG" 2>&1
if cmp -s "$ROOT/output_mix_co_hn/matching_results.tsv" "$ROOT/output_mix_co_hn_p/matching_results.tsv"; then
    echo "MATCHING IDENTICAL to output_mix_co_hn (LB 0.985961)" >> "$LOG"
else
    echo "MATCHING DIFFERS from output_mix_co_hn" >> "$LOG"
    python compare_outputs.py output_mix_co_hn output_mix_co_hn_p >> "$LOG" 2>&1
fi
ls -l "$ROOT/output_mix_co_hn/candidate_pairs.tsv" "$ROOT/output_mix_co_hn_p/candidate_pairs.tsv" >> "$LOG"
echo "PRUNE DONE $(date)" >> "$LOG"
