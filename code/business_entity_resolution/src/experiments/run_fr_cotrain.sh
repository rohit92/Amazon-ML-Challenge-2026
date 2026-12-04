#!/usr/bin/env bash
# France co-training (round 3): same recipe as run_fr_round2.sh, plus up to 100k + 100k pairs where
# pipeline B is sure (>= 0.97 / <= 0.03) and our round-2 model is not (0.1 < p < 0.9); positives must
# be the record's best S1 under B and not contradicted by our model (france_pseudo.py --cotrain).
# Both our cross-encoders are fine-tuned again from their original weights, France is re-scored,
# re-ensembled with B's France export, and US / India are taken from the _ts ensemble.
# Usage: ./run_fr_cotrain.sh [THEIR_FR_TEST.tsv.gz]        Result: submissions/ens_mix_co
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$(cd ../../.. && pwd)"
export ER_WORK_DIR="$ROOT/cache_v8" ER_REL_FAMILY=1 ER_CE_SUFFIXES=",_v2" ER_S2_SUPPORT=1
LOG="$ROOT/logs/fr_cotrain.log"
THEIRS="${1:-$ROOT/pipeline_b_exports/v4fr_test_final.tsv.gz}"
if [ -f "$ROOT/.venv/bin/activate" ]; then source "$ROOT/.venv/bin/activate"; fi

python france_pseudo.py --country France --n 400000 --other "$THEIRS" --other-col p_final \
    --ours-probs test_probs_stage2_r2.npy --out-name pseudo_fr_co.parquet --s1s1 150000 --cotrain 100000 > "$LOG" 2>&1
python train_ce.py --init ce_model_v2 --pseudo pseudo_fr_co.parquet --n-pos 200000 --n-neg 200000 --hard-k 12 \
    --lr 2e-5 --out ce_model_v2_fr_co >> "$LOG" 2>&1
python score_ce.py --model ce_model_v2_fr_co --sets test --country France --suffix _v2_fr_co >> "$LOG" 2>&1
python train_ce.py --init ce_model --pseudo pseudo_fr_co.parquet --n-pos 200000 --n-neg 200000 \
    --lr 2e-5 --out ce_model_fr1_co >> "$LOG" 2>&1
python score_ce.py --model ce_model_fr1_co --sets test --country France --suffix _fr1_co >> "$LOG" 2>&1
ER_OVERRIDE_PROBS=test_probs_stage2_co.npy python stage2.py --predict --ce-override ce_test_fr1_co.npy,ce_test_v2_fr_co.npy \
    --override-sfx ",_v2" --out-dir output_fr_co >> "$LOG" 2>&1
python ensemble.py "$THEIRS" --their-col p_final --out-dir output_ens_co --ours-probs test_probs_stage2_co.npy >> "$LOG" 2>&1
python merge_by_country.py output_ens_ts output_ens_co --b-countries France --out-dir output_mix_co >> "$LOG" 2>&1
(cd "$ROOT/student_resource" && python3 utils/validate_submission.py --matching ../output_mix_co/matching_results.tsv \
    --candidate ../output_mix_co/candidate_pairs.tsv --test-dir dataset/test) >> "$LOG" 2>&1
mkdir -p "$ROOT/submissions/ens_mix_co"
cp "$ROOT/output_mix_co/matching_results.tsv" "$ROOT/submissions/ens_mix_co/"
python type_check.py output_mix output_mix_co >> "$LOG" 2>&1
echo "COTRAIN DONE $(date)" >> "$LOG"
