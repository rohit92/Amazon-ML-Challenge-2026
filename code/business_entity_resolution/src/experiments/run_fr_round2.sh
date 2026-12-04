#!/usr/bin/env bash
# France self-training round 2: pseudo-labels from the France-ADAPTED predictions of both pipelines
# (ours: test_probs_stage2_fr2.npy, theirs: their France-adapted export), 400k + 400k pairs, then
# + 150k look-alike France S1-S1 pairs as CERTAIN negatives (S1 is deduplicated), then fine-tune BOTH
# our cross-encoders again from their original weights, re-score France, re-ensemble.
# Usage: ./run_fr_round2.sh THEIR_FR_TEST.tsv.gz        Result: submissions/ens_fr_r2
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$(cd ../../.. && pwd)"
export ER_WORK_DIR="$ROOT/cache_v8" ER_REL_FAMILY=1 ER_CE_SUFFIXES=",_v2" ER_S2_SUPPORT=1
export ER_OVERRIDE_PROBS=test_probs_stage2_r2.npy
LOG="$ROOT/logs/fr_round2.log"
THEIRS="$1"
if [ -f "$ROOT/.venv/bin/activate" ]; then source "$ROOT/.venv/bin/activate"; fi

python france_pseudo.py --country France --n 400000 --other "$THEIRS" --other-col p_final \
    --ours-probs test_probs_stage2_fr2.npy --out-name pseudo_fr_r2.parquet --s1s1 150000 > "$LOG" 2>&1
python train_ce.py --init ce_model_v2 --pseudo pseudo_fr_r2.parquet --n-pos 200000 --n-neg 200000 --hard-k 12 \
    --lr 2e-5 --out ce_model_v2_fr_r2 >> "$LOG" 2>&1
python score_ce.py --model ce_model_v2_fr_r2 --sets test --country France --suffix _v2_fr_r2 >> "$LOG" 2>&1
python train_ce.py --init ce_model --pseudo pseudo_fr_r2.parquet --n-pos 200000 --n-neg 200000 \
    --lr 2e-5 --out ce_model_fr1_r2 >> "$LOG" 2>&1
python score_ce.py --model ce_model_fr1_r2 --sets test --country France --suffix _fr1_r2 >> "$LOG" 2>&1
python stage2.py --predict --ce-override ce_test_fr1_r2.npy,ce_test_v2_fr_r2.npy --override-sfx ",_v2" \
    --out-dir output_fr_r2 >> "$LOG" 2>&1
python ensemble.py "$THEIRS" --their-col p_final --out-dir output_ens_fr_r2 --ours-probs test_probs_stage2_r2.npy >> "$LOG" 2>&1
(cd "$ROOT/student_resource" && python3 utils/validate_submission.py --matching ../output_ens_fr_r2/matching_results.tsv \
    --candidate ../output_ens_fr_r2/candidate_pairs.tsv --test-dir dataset/test) >> "$LOG" 2>&1
mkdir -p "$ROOT/submissions/ens_fr_r2"
cp "$ROOT/output_ens_fr_r2/matching_results.tsv" "$ROOT/submissions/ens_fr_r2/"
echo "FR_R2 DONE $(date)" >> "$LOG"
