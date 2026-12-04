#!/usr/bin/env bash
# Stage 2 + same-name twin features (ER_S2_TWIN=1, tag _ts4), run after run_ce3.sh.
# Uses the third cross-encoder only if it improved validation (ensemble_decision_ts3 > _ts).
# Results: submissions/ens_mix4_hn (France round 2) and submissions/ens_mix4_co_hn (France co-training)
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$(cd ../../.. && pwd)"
export ER_WORK_DIR="$ROOT/cache_v8" ER_REL_FAMILY=1 ER_S2_SUPPORT=1
LOG="$ROOT/logs/twin.log"
B_VAL="$ROOT/pipeline_b_exports/v4_val_final.tsv.gz"
B_TEST="${1:-$ROOT/pipeline_b_exports/v4fr_test_final.tsv.gz}"
if [ -f "$ROOT/.venv/bin/activate" ]; then source "$ROOT/.venv/bin/activate"; fi

SFX=$(python - <<'EOF'
import json, os
w = os.environ["ER_WORK_DIR"]
f = lambda n: json.load(open(f"{w}/{n}"))["valid_f05"] if os.path.exists(f"{w}/{n}") else -1
print(",_v2,_v3" if f("ensemble_decision_ts3.json") > f("ensemble_decision_ts.json") else ",_v2")
EOF
)
echo "cross-encoders used: '$SFX'" > "$LOG"
ER_CE_SUFFIXES="$SFX" ER_S2_TSIDE=1 ER_S2_TWIN=1 ER_S2_TAG=_ts4 python stage2.py >> "$LOG" 2>&1
python compare_ensemble.py "$B_VAL" --ours part3_stage2_ts4.parquet --col q --out ensemble_decision_ts4.json >> "$LOG" 2>&1
python - >> "$LOG" 2>&1 <<'EOF'
import json, os
w = os.environ["ER_WORK_DIR"]
f = lambda n: json.load(open(f"{w}/{n}"))["valid_f05"] if os.path.exists(f"{w}/{n}") else float("nan")
print(f"TWIN GATE: ensemble F0.5  _ts {f('ensemble_decision_ts.json'):.5f} | _ts3 {f('ensemble_decision_ts3.json'):.5f} "
      f"| _ts4 (twins) {f('ensemble_decision_ts4.json'):.5f}")
EOF
ER_S2_TAG=_ts4 python stage2.py --predict --out-dir output_ts4 >> "$LOG" 2>&1
python ensemble.py "$B_TEST" --their-col p_final --decision ensemble_decision_ts4.json \
    --ours-probs test_probs_stage2_ts4.npy --out-dir output_ens_ts4 >> "$LOG" 2>&1
for PAIR in output_ens_fr_r2:mix4 output_ens_co:mix4_co; do
    FR="${PAIR%%:*}"
    NAME="${PAIR##*:}"
    python merge_by_country.py output_ens_ts4 "$FR" --b-countries auto --out-dir "output_$NAME" >> "$LOG" 2>&1
    python brand_rule.py test --base-out "output_$NAME" --out-dir "output_${NAME}_hn" --a 0.5 --m 0.2 --hn-first >> "$LOG" 2>&1
    (cd "$ROOT/student_resource" && python3 utils/validate_submission.py --matching "../output_${NAME}_hn/matching_results.tsv" \
        --candidate "../output_${NAME}_hn/candidate_pairs.tsv" --test-dir dataset/test) >> "$LOG" 2>&1
    mkdir -p "$ROOT/submissions/ens_${NAME}_hn"
    cp "$ROOT/output_${NAME}_hn/matching_results.tsv" "$ROOT/submissions/ens_${NAME}_hn/"
done
echo "TWIN DONE $(date)" >> "$LOG"
