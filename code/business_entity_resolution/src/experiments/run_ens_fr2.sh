#!/usr/bin/env bash
# ens_v9fr2 = ens_v9fr with BOTH of our cross-encoders adapted to France (CE v1 as well as CE v2),
# so stage 2 no longer mixes a French-naive and a French-adapted score. US / India unchanged.
# Needs run_ens_fr.sh to have finished (pseudo_fr.parquet, ce_test_v2_fr.npy). Result: submissions/ens_v9fr2.
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$(cd ../../.. && pwd)"
export ER_WORK_DIR="$ROOT/cache_v8" ER_REL_FAMILY=1 ER_CE_SUFFIXES=",_v2" ER_S2_SUPPORT=1
export ER_OVERRIDE_PROBS=test_probs_stage2_fr2.npy
LOG="$ROOT/logs"
THEIRS="${1:-$ROOT/pipeline_b_exports/v4_test_final.tsv.gz}"
if [ -f "$ROOT/.venv/bin/activate" ]; then source "$ROOT/.venv/bin/activate"; fi

python train_ce.py --init ce_model --pseudo pseudo_fr.parquet --n-pos 150000 --n-neg 150000 --lr 2e-5 \
    --out ce_model_fr1 > "$LOG/ens_fr2.log" 2>&1
python score_ce.py --model ce_model_fr1 --sets test --country France --suffix _fr1 >> "$LOG/ens_fr2.log" 2>&1
python stage2.py --predict --ce-override ce_test_fr1.npy,ce_test_v2_fr.npy --override-sfx ",_v2" \
    --out-dir output_v9fr2 >> "$LOG/ens_fr2.log" 2>&1
python ensemble.py "$THEIRS" --their-col p_final --out-dir output_ens_v9fr2 \
    --ours-probs test_probs_stage2_fr2.npy >> "$LOG/ens_fr2.log" 2>&1
(cd "$ROOT/student_resource" && python3 utils/validate_submission.py --matching ../output_ens_v9fr2/matching_results.tsv \
    --candidate ../output_ens_v9fr2/candidate_pairs.tsv --test-dir dataset/test) >> "$LOG/ens_fr2.log" 2>&1
mkdir -p "$ROOT/submissions/ens_v9fr2"
cp "$ROOT/output_ens_v9fr2/matching_results.tsv" "$ROOT/submissions/ens_v9fr2/"
echo "ENS_FR2 DONE $(date)" >> "$LOG/ens_fr2.log"
