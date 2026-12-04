#!/usr/bin/env bash
# waits for run_ce3.sh to finish, then runs run_twin.sh (only if CE3 succeeded)
cd "$(dirname "$0")"
until grep -qE "CE3 DONE|Traceback" "$HOME/project_ml/logs/ce3.log"; do sleep 60; done
grep -q "CE3 DONE" "$HOME/project_ml/logs/ce3.log" && ./run_twin.sh
