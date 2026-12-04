#!/usr/bin/env bash
# ens_v9fr = ens_v9 with a France-adapted cross-encoder on our side:
#   1. pseudo-labels for France test pairs where BOTH pipelines agree (>= 0.97 / <= 0.03)
#   2. fine-tune ce_model_v2 on them (+ some original training pairs) -> ce_model_v2_fr
#   3. re-score only France test pairs, re-run stage 2 with those scores, re-ensemble
# US / India predictions are unchanged. Result: submissions/ens_v9fr.
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$(cd ../../.. && pwd)"
export ER_WORK_DIR="$ROOT/cache_v8" ER_REL_FAMILY=1 ER_CE_SUFFIXES=",_v2" ER_S2_SUPPORT=1
LOG="$ROOT/logs"
THEIRS="$ROOT/pipeline_b_exports/v4_test_final.tsv.gz"
if [ -f "$ROOT/.venv/bin/activate" ]; then source "$ROOT/.venv/bin/activate"; fi

python france_pseudo.py --country France --n 150000 --other "$THEIRS" --other-col p_final > "$LOG/ens_fr.log" 2>&1
python train_ce.py --init ce_model_v2 --pseudo pseudo_fr.parquet --n-pos 150000 --n-neg 150000 --hard-k 12 \
    --lr 2e-5 --out ce_model_v2_fr >> "$LOG/ens_fr.log" 2>&1
python score_ce.py --model ce_model_v2_fr --sets test --country France --suffix _v2_fr >> "$LOG/ens_fr.log" 2>&1
python stage2.py --predict --ce-override ce_test_v2_fr.npy --override-sfx _v2 --out-dir output_v9fr >> "$LOG/ens_fr.log" 2>&1
python ensemble.py "$THEIRS" --their-col p_final --out-dir output_ens_v9fr \
    --ours-probs test_probs_stage2_override.npy >> "$LOG/ens_fr.log" 2>&1
(cd "$ROOT/student_resource" && python3 utils/validate_submission.py --matching ../output_ens_v9fr/matching_results.tsv \
    --candidate ../output_ens_v9fr/candidate_pairs.tsv --test-dir dataset/test) >> "$LOG/ens_fr.log" 2>&1
mkdir -p "$ROOT/submissions/ens_v9fr"
cp "$ROOT/output_ens_v9fr/matching_results.tsv" "$ER_WORK_DIR/pseudo_fr.parquet" "$ROOT/submissions/ens_v9fr/"
echo "ENS_FR DONE $(date)" >> "$LOG/ens_fr.log"
