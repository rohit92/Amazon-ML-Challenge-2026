#!/usr/bin/env bash
# France-only logit shift on top of the _ts ensemble (run after run_tside_w.sh).
# Label-free evidence (country_check.py): France gets 3.26 links per S1 against 3.39 in US / India
# (train truth 3.46 in both), with too many S1 at 1-2 links and too few at 5-6+, and twice as many
# undecided pairs — both pipelines are under-confident on French data they never had labels for.
# delta 1.0 / 1.5 bring France to 3.35 / 3.40 links per S1. Results: submissions/ens_tse_fr10, ens_tse_fr15
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$(cd ../../.. && pwd)"
export ER_WORK_DIR="$ROOT/cache_v8" ER_REL_FAMILY=1
LOG="$ROOT/logs/frshift.log"
B_TEST="${1:-$ROOT/pipeline_b_exports/v4fr_test_final.tsv.gz}"
if [ -f "$ROOT/.venv/bin/activate" ]; then source "$ROOT/.venv/bin/activate"; fi

: > "$LOG"
for D in 1.0 1.5; do
    TAG="fr${D/./}"
    python country_check.py "$B_TEST" --ours-probs test_probs_stage2_ts_r2.npy --decision ensemble_decision_tse.json \
        --delta "$D" --out-dir "output_tse_$TAG" >> "$LOG" 2>&1
    (cd "$ROOT/student_resource" && python3 utils/validate_submission.py --matching "../output_tse_$TAG/matching_results.tsv" \
        --candidate "../output_tse_$TAG/candidate_pairs.tsv" --test-dir dataset/test) >> "$LOG" 2>&1
    mkdir -p "$ROOT/submissions/ens_tse_$TAG"
    cp "$ROOT/output_tse_$TAG/matching_results.tsv" "$ROOT/submissions/ens_tse_$TAG/"
done
echo "FRSHIFT DONE $(date)" >> "$LOG"
