#!/usr/bin/env bash
# Final mix by country:
#   US / India : output_ens_ts  (stage 2 with record-side features, validated +0.00024)
#   France     : round-2 France-adapted ensemble (test_probs_stage2_r2.npy + ensemble_decision.json),
#                with a France-only logit shift delta (France is under-linked: 3.26 links per S1 vs
#                3.39 in US / India, train truth 3.46) — record-side features are left out for France
#                (never validated on French data, and they cut France's links further).
# Results: submissions/ens_mix_fr10 (France delta 1.0) and submissions/ens_mix (France delta 0)
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$(cd ../../.. && pwd)"
export ER_WORK_DIR="$ROOT/cache_v8" ER_REL_FAMILY=1
LOG="$ROOT/logs/mix.log"
B_TEST="${1:-$ROOT/pipeline_b_exports/v4fr_test_final.tsv.gz}"
if [ -f "$ROOT/.venv/bin/activate" ]; then source "$ROOT/.venv/bin/activate"; fi

validate() {   # $1 = output folder (in ROOT), $2 = name under submissions/
    (cd "$ROOT/student_resource" && python3 utils/validate_submission.py --matching "../$1/matching_results.tsv" \
        --candidate "../$1/candidate_pairs.tsv" --test-dir dataset/test) >> "$LOG" 2>&1
    mkdir -p "$ROOT/submissions/$2"
    cp "$ROOT/$1/matching_results.tsv" "$ROOT/submissions/$2/"
}

python country_check.py "$B_TEST" --delta 1.0 --out-dir output_r2_fr10 > "$LOG" 2>&1
python merge_by_country.py output_ens_ts output_r2_fr10 --b-countries France --out-dir output_mix_fr10 >> "$LOG" 2>&1
validate output_mix_fr10 ens_mix_fr10
python merge_by_country.py output_ens_ts output_ens_fr_r2 --b-countries France --out-dir output_mix >> "$LOG" 2>&1
validate output_mix ens_mix
echo "MIX DONE $(date)" >> "$LOG"
