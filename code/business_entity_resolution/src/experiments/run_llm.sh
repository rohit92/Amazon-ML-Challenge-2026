#!/usr/bin/env bash
# Gate 1: Qwen3-0.6B reranker on the pairs the A+B ensemble (after France round 2) is unsure about.
#   1. fine-tune Qwen3-0.6B on part-0 hard pairs + 100k France pseudo-labels (round 2)
#   2. tune lam + decision rule on the S1 held out in both pipelines (2-fold CV, lam=0 = no change)
#   3. test: output_llm (LLM on all countries) and output_llm_nofr (France left as in the ensemble)
# Usage: ./run_llm.sh [THEIR_TEST.tsv.gz]      Result: submissions/ens_llm, submissions/ens_llm_nofr
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$(cd ../../.. && pwd)"
export ER_WORK_DIR="$ROOT/cache_v8" ER_REL_FAMILY=1 ER_CE_SUFFIXES=",_v2" ER_S2_SUPPORT=1
LOG="$ROOT/logs/llm.log"
B_VAL="$ROOT/pipeline_b_exports/v4_val_final.tsv.gz"
B_TEST="${1:-$ROOT/pipeline_b_exports/v4fr_test_final.tsv.gz}"
if [ -f "$ROOT/.venv/bin/activate" ]; then source "$ROOT/.venv/bin/activate"; fi

validate() {   # $1 = output folder (in ROOT), $2 = name under submissions/
    (cd "$ROOT/student_resource" && python3 utils/validate_submission.py --matching "../$1/matching_results.tsv" \
        --candidate "../$1/candidate_pairs.tsv" --test-dir dataset/test) >> "$LOG" 2>&1
    mkdir -p "$ROOT/submissions/$2"
    cp "$ROOT/$1/matching_results.tsv" "$ROOT/submissions/$2/"
}

python train_llm.py --n-pos 120000 --n-neg 120000 --extra pseudo_fr_r2.parquet --out llm_model > "$LOG" 2>&1
python llm_rerank.py val "$B_VAL" --models llm_model >> "$LOG" 2>&1
python llm_rerank.py test "$B_TEST" --ours-probs test_probs_stage2_r2.npy --out-dir output_llm >> "$LOG" 2>&1
validate output_llm ens_llm
python llm_rerank.py test "$B_TEST" --ours-probs test_probs_stage2_r2.npy --out-dir output_llm_nofr \
    --skip-country France >> "$LOG" 2>&1
validate output_llm_nofr ens_llm_nofr
echo "LLM DONE $(date)" >> "$LOG"
