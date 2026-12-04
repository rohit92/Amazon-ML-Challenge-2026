#!/usr/bin/env bash
# Build the final mix from the best validated pieces:
#   US / India : the record-side stage-2 variant with the best validation F0.5 among _ts, _ts3
#                (3 cross-encoders) and _ts4 (+ twin features), ensembled with pipeline B
#   France     : France co-training (test_probs_stage2_co.npy; LB 0.985961 vs 0.985773 without it)
#   then merge by country, name-less record rule, validation, comparison with output_mix_co_hn.
# Usage: ./run_final.sh [B_TEST.tsv.gz] [B_VAL.tsv.gz]
#   B_TEST defaults to B's France-adapted export v4fr_test_final.tsv.gz. With B_VAL (needed when B's
#   US/India model changed) the ensemble weights and rules are re-tuned on the S1 held out in both.
# Result: submissions/ens_final_<variant> (with a B_TEST argument: ..._nb, log logs/final_nb.log)
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$(cd ../../.. && pwd)"
export ER_WORK_DIR="${ER_WORK_DIR:-$ROOT/cache_v8}" ER_REL_FAMILY=1 ER_S2_SUPPORT=1
B_TEST="${1:-$ROOT/pipeline_b_exports/v4fr_test_final.tsv.gz}"
B_VAL="${2:-}"
# B_FR (env): a separate pipeline-B export for France, e.g. B's France-adapted v4fr when the new
# model was not adapted to France. The France ensemble then keeps the decision tuned with that export.
B_FR="${B_FR:-$B_TEST}"
TAGB=""
if [ $# -ge 1 ]; then TAGB="_nb"; fi          # a new pipeline-B export: keep its outputs separate
LOG="$ROOT/logs/final${TAGB}.log"
if [ -f "$ROOT/.venv/bin/activate" ]; then source "$ROOT/.venv/bin/activate"; fi

: > "$LOG"
VARIANT=$(python - <<'EOF'
import json, os
w = os.environ["ER_WORK_DIR"]
probs = {"_ts": "test_probs_stage2_ts_r2.npy", "_ts3": "test_probs_stage2_ts3.npy", "_ts4": "test_probs_stage2_ts4.npy"}
# _ts3 / _ts4 add stages to the pipeline, so they must beat _ts by a real margin, not noise
MARGIN = 0.0002
base = json.load(open(f"{w}/ensemble_decision_ts.json"))["valid_f05"]
best, score = "_ts", base
for tag, pr in probs.items():
    d, p = f"{w}/ensemble_decision{tag}.json", f"{w}/{pr}"
    if tag != "_ts" and os.path.exists(d) and os.path.exists(p) and os.path.exists(f"{w}/part3_stage2{tag}.parquet"):
        f = json.load(open(d))["valid_f05"]
        if f >= base + MARGIN and f > score:
            best, score = tag, f
print(best)
EOF
)
case "$VARIANT" in
    _ts) PROBS=test_probs_stage2_ts_r2.npy ;;
    _ts3) PROBS=test_probs_stage2_ts3.npy ;;
    _ts4) PROBS=test_probs_stage2_ts4.npy ;;
esac
DEC_US="ensemble_decision${VARIANT}.json"
DEC_FR=ensemble_decision.json
if [ -n "$B_VAL" ]; then
    python compare_ensemble.py "$B_VAL" --ours "part3_stage2${VARIANT}.parquet" --col q --out "ensemble_decision${VARIANT}_nb.json" >> "$LOG" 2>&1
    python compare_ensemble.py "$B_VAL" --ours part3_stage2.parquet --col q --out ensemble_decision_nb.json >> "$LOG" 2>&1
    DEC_US="ensemble_decision${VARIANT}_nb.json"
    DEC_FR=ensemble_decision_nb.json
    if [ "$B_FR" != "$B_TEST" ]; then DEC_FR=ensemble_decision.json; fi
fi
NAME="final${VARIANT}${TAGB}"
echo "US/India variant $VARIANT ($PROBS, $DEC_US, B $B_TEST); France co-training ($DEC_FR, B $B_FR)" >> "$LOG"
python ensemble.py "$B_TEST" --decision "$DEC_US" --ours-probs "$PROBS" --out-dir "output_ens_us_$NAME" >> "$LOG" 2>&1
python ensemble.py "$B_FR" --decision "$DEC_FR" --ours-probs test_probs_stage2_co.npy --out-dir "output_ens_fr_$NAME" >> "$LOG" 2>&1
python merge_by_country.py "output_ens_us_$NAME" "output_ens_fr_$NAME" --b-countries auto --out-dir "output_mix_$NAME" >> "$LOG" 2>&1
python brand_rule.py test --base-out "output_mix_$NAME" --out-dir "output_$NAME" --a 0.5 --m 0.2 --hn-first >> "$LOG" 2>&1
(cd "$ROOT/student_resource" && python3 utils/validate_submission.py --matching "../output_$NAME/matching_results.tsv" \
    --candidate "../output_$NAME/candidate_pairs.tsv" --test-dir dataset/test) >> "$LOG" 2>&1
mkdir -p "$ROOT/submissions/ens_$NAME"
cp "$ROOT/output_$NAME/matching_results.tsv" "$ROOT/submissions/ens_$NAME/"
if [ -d "$ROOT/output_mix_co_hn" ]; then python compare_outputs.py output_mix_co_hn "output_$NAME" >> "$LOG" 2>&1; fi
echo "FINAL DONE ens_$NAME $(date)" >> "$LOG"
