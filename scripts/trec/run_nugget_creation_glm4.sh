#!/usr/bin/env bash
set -euo pipefail

# Extract nuggets from ClueWeb candidate docs using glm-4-32b (Ollama),
# then aggregate into a single nuggets file per track.
#
# Two-step pipeline:
#   1. single_create.py extracts per-doc nuggets from candidate docs
#   2. 06_aggregate_nuggets.py merges per-doc nuggets into topic-level nuggets
#
# Output:
#   Query_variant_sensitivity/data/glm4_nuggets/{cw09,cw12}/nuggets.json
#
# Usage:
#   bash scripts/clueweb/run_nugget_creation_glm4.sh                  # both tracks
#   bash scripts/clueweb/run_nugget_creation_glm4.sh --track cw09     # cw09 only
#   bash scripts/clueweb/run_nugget_creation_glm4.sh --track cw12     # cw12 only
#
# Prerequisites:
#   - Ollama running with sammcj/glm-4-32b-0414:q6_k pulled
#   - Candidate doc files at NUGGET_DOCS_DIR (run prep_clueweb_nugget_docs.py first)
#
# Resume: single_create.py skips existing per-doc outputs, so re-running
#         after a crash safely resumes. Delete partial outputs to redo.

MODEL="${MODEL:-sammcj/glm-4-32b-0414:q6_k}"
BATCH_SIZE="${BATCH_SIZE:-1}"
BATCH_DELAY="${BATCH_DELAY:-0}"
NUGGET_DOCS_DIR="${NUGGET_DOCS_DIR:-Query_variant_sensitivity/data/clueweb_nugget_docs}"
OUTPUT_BASE="${OUTPUT_BASE:-Query_variant_sensitivity/data/glm4_nuggets}"
TRACK="all"

while [[ $# -gt 0 ]]; do
    case $1 in
        --track) TRACK="$2"; shift 2;;
        --model) MODEL="$2"; shift 2;;
        --batch_size) BATCH_SIZE="$2"; shift 2;;
        --batch_delay) BATCH_DELAY="$2"; shift 2;;
        --nugget_docs) NUGGET_DOCS_DIR="$2"; shift 2;;
        --output) OUTPUT_BASE="$2"; shift 2;;
        *) echo "Unknown arg: $1"; exit 1;;
    esac
done

echo "============================================"
echo "  ClueWeb Nugget Creation"
echo "  Model: ${MODEL}"
echo "  Track: ${TRACK}"
echo "  Input: ${NUGGET_DOCS_DIR}"
echo "  Output: ${OUTPUT_BASE}"
echo "============================================"
echo ""

run_track() {
    local track="$1"
    local input_dir="${NUGGET_DOCS_DIR}/${track}"
    local output_dir="${OUTPUT_BASE}/${track}"

    if [ ! -d "$input_dir" ]; then
        echo "ERROR: Input dir not found: $input_dir"
        echo "  Run prep_clueweb_nugget_docs.py first to create candidate doc files."
        return 1
    fi

    local total
    total=$(find "$input_dir" -name "*.json" | wc -l)
    echo "=== ${track}: Extracting nuggets from ${total} topic files ==="

    for f in "$input_dir"/*.json; do
        topic=$(basename "$f" .json)
        echo "  Processing ${track}/${topic}..."
        python nuggetize/single_create.py \
            --input "$f" \
            --output "$output_dir" \
            --model "$MODEL" \
            --batch_size "$BATCH_SIZE" --batch_delay "$BATCH_DELAY"
    done

    echo ""
    echo "=== ${track}: Aggregating nuggets ==="
    local desc_file="Query_variant_sensitivity/data/description/${track}.json"
    python scripts/clueweb/aggregate_clueweb_nuggets.py \
        --nuggets_dir "$output_dir" \
        --descriptions "$desc_file" \
        --num_variants 10

    echo "=== ${track}: Done ==="
    echo "  Topic-level:  $output_dir/nuggets.json"
    echo "  Per-set:      $output_dir/nuggets_per_set/"
    echo ""
}

if [ "$TRACK" = "all" ] || [ "$TRACK" = "cw09" ]; then
    run_track "cw09"
fi

if [ "$TRACK" = "all" ] || [ "$TRACK" = "cw12" ]; then
    run_track "cw12"
fi

echo "=== All done ==="
