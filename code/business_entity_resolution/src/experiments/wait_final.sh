#!/usr/bin/env bash
# waits until the CE3 / twin experiments are finished (or failed), then builds the final mix
cd "$(dirname "$0")"
while pgrep -f "run_ce3.sh|wait_twin.sh|run_twin.sh" > /dev/null; do sleep 60; done
./run_final.sh
