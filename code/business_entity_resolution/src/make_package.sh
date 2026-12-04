#!/usr/bin/env bash
# Build the final submission zip:
#   <TEAM>_submission.zip   (no wrapper folder: these entries sit at the zip root)
#   ├── output/{matching_results.tsv, candidate_pairs.tsv}      (from the chosen run's output folder)
#   ├── code/business_entity_resolution/{src/ (incl. src/pipeline_b/, src/experiments/), README.md, requirements.txt}
#   └── Documentation_template.md
# Usage: ./make_package.sh TEAM_NAME OUTPUT_FOLDER [PIPELINE_B_CODE_ZIP]
#   e.g. ./make_package.sh Octave output pipeline_b_exports/ber_src_final.zip
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$(cd ../../.. && pwd)"
TEAM="$1"
OUT="$ROOT/$2"
MATE_ZIP="${3:-}"
STAGE="$ROOT/package_build/${TEAM}_submission"

rm -rf "$STAGE"
mkdir -p "$STAGE/output" "$STAGE/code/business_entity_resolution"
cp "$OUT/matching_results.tsv" "$OUT/candidate_pairs.tsv" "$STAGE/output/"

CODE="$STAGE/code/business_entity_resolution"
mkdir -p "$CODE/src"
cp "$ROOT/code/business_entity_resolution/src/"*.py "$ROOT/code/business_entity_resolution/src/"*.sh "$CODE/src/"
if [ -d "$ROOT/code/business_entity_resolution/src/experiments" ]; then
    mkdir -p "$CODE/src/experiments"
    cp "$ROOT/code/business_entity_resolution/src/experiments/"* "$CODE/src/experiments/"
fi
cp "$ROOT/code/business_entity_resolution/README.md" "$ROOT/code/business_entity_resolution/requirements.txt" "$CODE/"
if [ -n "$MATE_ZIP" ]; then
    # pipeline B's code zip holds business_entity_resolution/{README.md, run_all.sh, src/, ...}
    TMP="$(mktemp -d)"
    unzip -q "$ROOT/$MATE_ZIP" -d "$TMP"
    mkdir -p "$CODE/src/pipeline_b"
    cp -R "$TMP/business_entity_resolution/." "$CODE/src/pipeline_b/"
    rm -rf "$TMP"
    sed -i.bak 's|code/business_entity_resolution/src|code/business_entity_resolution/src/pipeline_b/src|; s|code/business_entity_resolution/run_all.sh|code/business_entity_resolution/src/pipeline_b/run_all.sh|' \
        "$CODE/src/pipeline_b/README.md" "$CODE/src/pipeline_b/run_all.sh"
    rm -f "$CODE/src/pipeline_b/README.md.bak" "$CODE/src/pipeline_b/run_all.sh.bak"
fi
cp "$ROOT/Documentation_template.md" "$STAGE/"

(cd "$STAGE" && rm -f "../${TEAM}_submission.zip" && zip -qr -9 "../${TEAM}_submission.zip" output code Documentation_template.md)
(cd "$ROOT/student_resource" && python3 utils/validate_submission.py --matching "$STAGE/output/matching_results.tsv" \
    --candidate "$STAGE/output/candidate_pairs.tsv" --test-dir dataset/test | tail -n 1)
ls -lh "$ROOT/package_build/${TEAM}_submission.zip"
unzip -l "$ROOT/package_build/${TEAM}_submission.zip" | tail -n 25
