#!/usr/bin/env bash
# Stage 2 + record-side features (ER_S2_TSIDE=1): how clearly the S1 stands out among ALL S1
# candidates of the S2/S3 record — aimed at records without an address (97.7% of them are a true
# copy of some S1 in train, yet they make up most of the missed true links on validation).
# All new files carry the tag _ts; the current v9 / round-2 files are not touched.
#   1. retrain stage 2 (part 1) and evaluate on part 3            -> part3_stage2_ts.parquet
#   2. ensemble weight + rule on the S1 held out in both pipelines -> ensemble_decision_ts.json
#   3. test with the France round-2 cross-encoders                 -> test_probs_stage2_ts_r2.npy
#   4. final ensemble with pipeline B's France-adapted export      -> submissions/ens_ts
# Usage: ./run_tside.sh [THEIR_TEST.tsv.gz]
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$(cd ../../.. && pwd)"
export ER_WORK_DIR="$ROOT/cache_v8" ER_REL_FAMILY=1 ER_CE_SUFFIXES=",_v2" ER_S2_SUPPORT=1 ER_S2_TSIDE=1 ER_S2_TAG=_ts
LOG="$ROOT/logs/tside.log"
B_VAL="$ROOT/pipeline_b_exports/v4_val_final.tsv.gz"
B_TEST="${1:-$ROOT/pipeline_b_exports/v4fr_test_final.tsv.gz}"
if [ -f "$ROOT/.venv/bin/activate" ]; then source "$ROOT/.venv/bin/activate"; fi

python - > "$LOG" 2>&1 <<'EOF'
import json, os
w = os.environ["ER_WORK_DIR"]
print("OLD stage-2 part3 F0.5:", json.load(open(f"{w}/stage2_decision.json"))["valid_f05"])
print("OLD ensemble weighted F0.5:", json.load(open(f"{w}/ensemble_decision.json"))["valid_f05"])
EOF
python stage2.py >> "$LOG" 2>&1
python compare_ensemble.py "$B_VAL" --ours part3_stage2_ts.parquet --col q --out ensemble_decision_ts.json >> "$LOG" 2>&1
ER_OVERRIDE_PROBS=test_probs_stage2_ts_r2.npy python stage2.py --predict \
    --ce-override ce_test_fr1_r2.npy,ce_test_v2_fr_r2.npy --override-sfx ",_v2" --out-dir output_ts_r2 >> "$LOG" 2>&1
python ensemble.py "$B_TEST" --their-col p_final --decision ensemble_decision_ts.json \
    --ours-probs test_probs_stage2_ts_r2.npy --out-dir output_ens_ts >> "$LOG" 2>&1
(cd "$ROOT/student_resource" && python3 utils/validate_submission.py --matching ../output_ens_ts/matching_results.tsv \
    --candidate ../output_ens_ts/candidate_pairs.tsv --test-dir dataset/test) >> "$LOG" 2>&1
mkdir -p "$ROOT/submissions/ens_ts"
cp "$ROOT/output_ens_ts/matching_results.tsv" "$ROOT/submissions/ens_ts/"
echo "TS DONE $(date)" >> "$LOG"
