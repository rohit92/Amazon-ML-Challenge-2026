#!/usr/bin/env bash
# v6fr = v6 with a France-adapted cross-encoder (self-training on the pipeline's own confident
# France test predictions). US / India scores are untouched; only France pairs are re-scored.
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$(cd ../../.. && pwd)"
LOG="$ROOT/logs"
if [ -f "$ROOT/.venv/bin/activate" ]; then source "$ROOT/.venv/bin/activate"; fi

python france_pseudo.py --country France --n 150000 > "$LOG/v6fr.log" 2>&1
python train_ce.py --init ce_model --pseudo pseudo_fr.parquet --n-pos 150000 --n-neg 150000 --lr 2e-5 \
    --out ce_model_fr >> "$LOG/v6fr.log" 2>&1
python score_ce.py --model ce_model_fr --sets test --country France --suffix _fr >> "$LOG/v6fr.log" 2>&1
python stage2.py --predict --ce-override ce_test_fr.npy --out-dir output_v6fr >> "$LOG/v6fr.log" 2>&1
(cd "$ROOT/student_resource" && python3 utils/validate_submission.py --matching ../output_v6fr/matching_results.tsv \
    --candidate ../output_v6fr/candidate_pairs.tsv --test-dir dataset/test) >> "$LOG/v6fr.log" 2>&1
mkdir -p "$ROOT/submissions/v6fr"
cp "$ROOT/output_v6fr/matching_results.tsv" "$ROOT/submissions/v6fr/"
echo "V6FR DONE $(date)" >> "$LOG/v6fr.log"
