#!/usr/bin/env bash
# Third cross-encoder for US / India (experiment, tag _ts3). multilingual-e5-small again, but
#   * trained on the S1 rows no other model has seen (split draw u in [0.6, 1.0); parts 1 and 3 stay unseen)
#   * Ditto-style attribute-tagged input ("[COL] name [VAL] ... [COL] address [VAL] ...")
#   * another seed
# Stage 2 (record-side features) is retrained with three cross-encoders and compared on the S1 held
# out in both pipelines against the current 0.98968. France rows keep coming from the France
# ensembles (round 2 / co-training), so France is not scored with this model.
# Results: submissions/ens_mix3_hn (France round 2) and submissions/ens_mix3_co_hn (France co-training)
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$(cd ../../.. && pwd)"
export ER_WORK_DIR="$ROOT/cache_v8" ER_REL_FAMILY=1 ER_S2_SUPPORT=1
LOG="$ROOT/logs/ce3.log"
B_VAL="$ROOT/pipeline_b_exports/v4_val_final.tsv.gz"
B_TEST="${1:-$ROOT/pipeline_b_exports/v4fr_test_final.tsv.gz}"
if [ -f "$ROOT/.venv/bin/activate" ]; then source "$ROOT/.venv/bin/activate"; fi

python train_ce.py --s1-range 0.6,1.0 --format ditto --seed 7 --n-pos 1500000 --n-neg 1500000 --hard-k 12 \
    --out ce_model_v3 > "$LOG" 2>&1
python score_ce.py --model ce_model_v3 --suffix _v3 --skip-country France >> "$LOG" 2>&1
ER_CE_SUFFIXES=",_v2,_v3" ER_S2_TSIDE=1 ER_S2_TAG=_ts3 python stage2.py >> "$LOG" 2>&1
python compare_ensemble.py "$B_VAL" --ours part3_stage2_ts3.parquet --col q --out ensemble_decision_ts3.json >> "$LOG" 2>&1
python - >> "$LOG" 2>&1 <<'EOF'
import json, os
w = os.environ["ER_WORK_DIR"]
old = json.load(open(f"{w}/ensemble_decision_ts.json"))["valid_f05"]
new = json.load(open(f"{w}/ensemble_decision_ts3.json"))["valid_f05"]
print(f"VAL GATE: ensemble F0.5 with 2 cross-encoders {old:.5f} -> with 3 {new:.5f} (gain {new - old:+.5f})")
EOF
ER_CE_SUFFIXES=",_v2,_v3" ER_S2_TAG=_ts3 python stage2.py --predict --out-dir output_ts3 >> "$LOG" 2>&1
python ensemble.py "$B_TEST" --their-col p_final --decision ensemble_decision_ts3.json \
    --ours-probs test_probs_stage2_ts3.npy --out-dir output_ens_ts3 >> "$LOG" 2>&1
for PAIR in output_ens_fr_r2:mix3 output_ens_co:mix3_co; do
    FR="${PAIR%%:*}"
    NAME="${PAIR##*:}"
    python merge_by_country.py output_ens_ts3 "$FR" --b-countries auto --out-dir "output_$NAME" >> "$LOG" 2>&1
    python brand_rule.py test --base-out "output_$NAME" --out-dir "output_${NAME}_hn" --a 0.5 --m 0.2 --hn-first >> "$LOG" 2>&1
    (cd "$ROOT/student_resource" && python3 utils/validate_submission.py --matching "../output_${NAME}_hn/matching_results.tsv" \
        --candidate "../output_${NAME}_hn/candidate_pairs.tsv" --test-dir dataset/test) >> "$LOG" 2>&1
    mkdir -p "$ROOT/submissions/ens_${NAME}_hn"
    cp "$ROOT/output_${NAME}_hn/matching_results.tsv" "$ROOT/submissions/ens_${NAME}_hn/"
done
echo "CE3 DONE $(date)" >> "$LOG"
