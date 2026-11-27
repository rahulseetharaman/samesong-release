#!/usr/bin/env bash
set -euo pipefail

# Run nugget assignment across ClueWeb gen paradigm answer files.
# Uses gemma3:4b (Ollama) to assign topic-level nuggets to each answer.
#
# Mirrors the CODEC script (run_nugget_assign_all.sh) but
# adapted for ClueWeb's set-based file layout.
#
# Usage:
#   bash scripts/clueweb/run_nugget_assignment.sh                          # all tracks + configs
#   bash scripts/clueweb/run_nugget_assignment.sh --track cw09             # cw09 only
#   bash scripts/clueweb/run_nugget_assignment.sh --track cw09 --config cw09_big_big
#
# Prerequisites:
#   - Ollama running with gemma3:4b (or MODEL override) pulled
#   - Per-set nuggets at NUGGETS_BASE (from run_nugget_creation_glm4.sh)
#   - Answer records at Query_variant_sensitivity/data/records/gen/

MODEL="${MODEL:-gemma3:4b}"
BATCH_SIZE="${BATCH_SIZE:-1}"
BATCH_DELAY="${BATCH_DELAY:-0}"
NUGGETS_BASE="${NUGGETS_BASE:-Query_variant_sensitivity/data/glm4_nuggets}"
RECORDS_BASE="${RECORDS_BASE:-Query_variant_sensitivity/data/records}"
ASSIGN_BASE="${ASSIGN_BASE:-Query_variant_sensitivity/data/glm4_assignment}"
TRACK="all"
CONFIG=""

while [[ $# -gt 0 ]]; do
    case $1 in
        --model) MODEL="$2"; shift 2;;
        --track) TRACK="$2"; shift 2;;
        --config) CONFIG="$2"; shift 2;;
        --batch_size) BATCH_SIZE="$2"; shift 2;;
        --batch_delay) BATCH_DELAY="$2"; shift 2;;
        --nuggets) NUGGETS_BASE="$2"; shift 2;;
        --output) ASSIGN_BASE="$2"; shift 2;;
        *) echo "Unknown arg: $1"; exit 1;;
    esac
done

echo "============================================"
echo "  ClueWeb Nugget Assignment"
echo "  Judge model: ${MODEL}"
echo "  Track: ${TRACK}"
echo "  Config: ${CONFIG:-all}"
echo "  Nuggets: ${NUGGETS_BASE}"
echo "  Output: ${ASSIGN_BASE}"
echo "============================================"
echo ""

run_config() {
    local paradigm="$1"
    local config="$2"
    local answer_dir="$3"
    local track="$4"
    local nuggets_dir="${NUGGETS_BASE}/${track}/nuggets_per_set"
    local out_dir="${ASSIGN_BASE}/${paradigm}/${config}"

    if [ ! -d "$nuggets_dir" ]; then
        echo "  ERROR: Nuggets dir not found: $nuggets_dir"
        echo "  Run run_nugget_creation_glm4.sh first."
        return 1
    fi

    local existing=0
    if [ -d "$out_dir" ]; then
        existing=$(find "$out_dir" -name "assigned_*.json" 2>/dev/null | wc -l)
    fi
    local total
    total=$(find "$answer_dir" -maxdepth 1 -name "*.json" 2>/dev/null | wc -l)

    echo "  RUN  ${paradigm}/${config} (${existing}/${total} done)"

    for f in "$answer_dir"/*.json; do
        topic=$(basename "$f" .json)
        # Skip if already assigned
        if [ -f "${out_dir}/assigned_${topic}.json" ]; then
            continue
        fi
        # Find matching per-set nuggets file
        local nuggets_file="${nuggets_dir}/${topic}.json"
        if [ ! -f "$nuggets_file" ]; then
            echo "    SKIP ${topic}: no nuggets file at ${nuggets_file}"
            continue
        fi
        python nuggetize/answer_assign.py \
            --input_path "$f" \
            --nuggets "$nuggets_file" \
            --output_dir "$out_dir" \
            --model "$MODEL" \
            --batch_size "$BATCH_SIZE" --batch_delay "$BATCH_DELAY" \
            --force
    done
}

# Determine which tracks/configs to run
TRACKS=()
if [ "$TRACK" = "all" ]; then
    TRACKS=("cw09" "cw12")
else
    TRACKS=("$TRACK")
fi

echo "=== Generation ==="
for track in "${TRACKS[@]}"; do
    # List configs for this track
    record_dir="${RECORDS_BASE}/gen"
    if [ ! -d "$record_dir" ]; then
        echo "  No records dir: $record_dir"
        continue
    fi
    for config_dir in "$record_dir"/${track}_*/; do
        [ -d "$config_dir" ] || continue
        config=$(basename "$config_dir")
        if [ -n "$CONFIG" ] && [ "$config" != "$CONFIG" ]; then
            continue
        fi
        run_config "gen" "$config" "$config_dir" "$track"
    done
done
echo ""

echo "=== Done ==="
echo "Results in ${ASSIGN_BASE}/"
