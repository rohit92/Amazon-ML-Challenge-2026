#!/usr/bin/env bash
# Rebuild the final mix (ens_mix_hn recipe) with pipeline B's NEW exports.
#   US / India : record-side stage 2 (_ts) + new B
#   France     : round-2 France-adapted pipeline A + new B
#   then merge by country and the name-less record rule, validate.
# Usage: ./run_newb.sh NEW_B_TEST.tsv.gz [NEW_B_VAL.tsv.gz]
#   With NEW_B_VAL (needed if B's US/India model changed) the ensemble weights and rules are re-tuned
#   on the S1 held out in both pipelines; without it the current weights/rules are reused.
# Result: submissions/ens_newb_hn (+ a comparison with output_mix_hn at the end of the log)
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$(cd ../../.. && pwd)"
export ER_WORK_DIR="$ROOT/cache_v8" ER_REL_FAMILY=1 ER_S2_SUPPORT=1
LOG="$ROOT/logs/newb.log"
NEWB_TEST="$1"
NEWB_VAL="${2:-}"
if [ -f "$ROOT/.venv/bin/activate" ]; then source "$ROOT/.venv/bin/activate"; fi

DEC_TS=ensemble_decision_ts.json
DEC_FR=ensemble_decision.json
: > "$LOG"
if [ -n "$NEWB_VAL" ]; then
    python compare_ensemble.py "$NEWB_VAL" --ours part3_stage2_ts.parquet --col q --out ensemble_decision_ts_newb.json >> "$LOG" 2>&1
    python compare_ensemble.py "$NEWB_VAL" --ours part3_stage2.parquet --col q --out ensemble_decision_newb.json >> "$LOG" 2>&1
    DEC_TS=ensemble_decision_ts_newb.json
    DEC_FR=ensemble_decision_newb.json
fi
echo "decisions used: $DEC_TS (US/India), $DEC_FR (France)" >> "$LOG"
python ensemble.py "$NEWB_TEST" --decision "$DEC_TS" --ours-probs test_probs_stage2_ts_r2.npy \
    --out-dir output_ens_ts_newb >> "$LOG" 2>&1
python ensemble.py "$NEWB_TEST" --decision "$DEC_FR" --ours-probs test_probs_stage2_r2.npy \
    --out-dir output_ens_fr_newb >> "$LOG" 2>&1
python merge_by_country.py output_ens_ts_newb output_ens_fr_newb --b-countries auto --out-dir output_mix_newb >> "$LOG" 2>&1
python brand_rule.py test --base-out output_mix_newb --out-dir output_mix_newb_hn --a 0.5 --m 0.2 --hn-first >> "$LOG" 2>&1
(cd "$ROOT/student_resource" && python3 utils/validate_submission.py --matching ../output_mix_newb_hn/matching_results.tsv \
    --candidate ../output_mix_newb_hn/candidate_pairs.tsv --test-dir dataset/test) >> "$LOG" 2>&1
mkdir -p "$ROOT/submissions/ens_newb_hn"
cp "$ROOT/output_mix_newb_hn/matching_results.tsv" "$ROOT/submissions/ens_newb_hn/"
python compare_outputs.py output_mix_hn output_mix_newb_hn >> "$LOG" 2>&1
echo "NEWB DONE $(date)" >> "$LOG"
