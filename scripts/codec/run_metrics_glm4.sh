#!/usr/bin/env bash
set -euo pipefail

# Compute utility metrics for every panel judged by the GLM-4 assignment run
# (scripts/codec/run_nugget_assign_all.sh). Mirrors nuggetize/metrics.py
# usage from codec/PIPELINE.md Step 6, just pointed at codec/glm4/assignment.
#
# Usage:
#   bash scripts/codec/run_metrics_glm4.sh

ASSIGN_BASE="codec/glm4/assignment"
METRICS_BASE="codec/glm4/metrics"

run_metrics() {
    local paradigm="$1"
    local config="$2"
    local in_dir="${ASSIGN_BASE}/${paradigm}/${config}"
    local out_dir="${METRICS_BASE}/${paradigm}/${config}"

    if [ ! -d "$in_dir" ] || [ -z "$(find "$in_dir" -name '*.json' -print -quit)" ]; then
        echo "  SKIP $paradigm/$config (no assignment output found)"
        return
    fi

    echo "  RUN  $paradigm/$config"
    python nuggetize/metrics.py --input_path "$in_dir" --output_dir "$out_dir"
}

for paradigm in gen ret rag; do
    echo "=== $paradigm ==="
    if [ -d "${ASSIGN_BASE}/${paradigm}" ]; then
        for config in $(ls "${ASSIGN_BASE}/${paradigm}"); do
            run_metrics "$paradigm" "$config"
        done
    fi
    echo ""
done

echo "=== Done. Check codec/glm4/metrics/*/*/summary.json for results ==="
