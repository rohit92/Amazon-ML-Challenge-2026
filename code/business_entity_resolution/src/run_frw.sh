#!/usr/bin/env bash
# France-weight variant of the final A + B(v6) ensemble (run after run_final.sh with the v6 files).
# France pairs are averaged with w_ours = W (default 0.35) instead of the 0.5 tuned on US/India:
# B's v6 is the more thoroughly France-adapted pipeline (French CE2 training, department -> region
# address fix). Same decision rule; US / India rows unchanged. France has no labels: the leaderboard decides.
# Optional THR / TMIN override the France decision's thr / t_min (threshold rule only).
# Usage: bash run_frw.sh [W] [THR] [TMIN]   Result: submissions/ens_frw<W>[t<THR>][m<TMIN>] (dots dropped)
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$(cd ../../.. && pwd)"
export ER_WORK_DIR="${ER_WORK_DIR:-$ROOT/cache_v8}" ER_REL_FAMILY=1 ER_S2_SUPPORT=1
W="${1:-0.35}"
THR="${2:-}"
TMIN="${3:-}"
TAG="frw${W/./}"
if [ -n "$THR" ]; then TAG="${TAG}t${THR/./}"; fi
if [ -n "$TMIN" ]; then TAG="${TAG}m${TMIN/./}"; fi
LOG="$ROOT/logs/$TAG.log"
B_TEST="${B_TEST:-$ROOT/pipeline_b_exports/last_files/v6_test_final.tsv.gz}"
if [ -f "$ROOT/.venv/bin/activate" ]; then source "$ROOT/.venv/bin/activate"; fi

python - "$W" "$TAG" "$THR" "$TMIN" > "$LOG" 2>&1 <<'EOF'
import json, os, sys
w = os.environ["ER_WORK_DIR"]
d = json.load(open(f"{w}/ensemble_decision_nb.json"))
d.pop("w_empty", None)
d["w_ours"] = float(sys.argv[1])
for arg, key in ((sys.argv[3], "thr"), (sys.argv[4], "t_min")):
    if arg:
        assert d.get("method") != "efm" and key in d, f"{key} override needs the threshold rule: {d}"
        d[key] = float(arg)
json.dump(d, open(f"{w}/ensemble_decision_nb_{sys.argv[2]}.json", "w"), indent=2)
print("France decision:", d)
EOF
python ensemble.py "$B_TEST" --decision "ensemble_decision_nb_$TAG.json" --ours-probs test_probs_stage2_co.npy \
    --out-dir "output_ens_fr_$TAG" >> "$LOG" 2>&1
python merge_by_country.py output_ens_us_final_ts_nb "output_ens_fr_$TAG" --b-countries auto --out-dir "output_mix_$TAG" >> "$LOG" 2>&1
python brand_rule.py test --base-out "output_mix_$TAG" --out-dir "output_$TAG" --a 0.5 --m 0.2 --hn-first >> "$LOG" 2>&1
(cd "$ROOT/student_resource" && python3 utils/validate_submission.py --matching "../output_$TAG/matching_results.tsv" \
    --candidate "../output_$TAG/candidate_pairs.tsv" --test-dir dataset/test) >> "$LOG" 2>&1
mkdir -p "$ROOT/submissions/ens_$TAG"
cp "$ROOT/output_$TAG/matching_results.tsv" "$ROOT/submissions/ens_$TAG/"
python compare_outputs.py output_final_ts_nb "output_$TAG" >> "$LOG" 2>&1
echo "FRW DONE ens_$TAG $(date)" >> "$LOG"
