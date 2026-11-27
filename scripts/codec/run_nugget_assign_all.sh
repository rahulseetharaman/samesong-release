#!/usr/bin/env bash
set -euo pipefail

# Run nugget assignment for ALL existing generated outputs using local Ollama GLM-4.
#
# Usage:
#   bash scripts/codec/run_nugget_assign_all.sh                          # default: glm4:32b
#   bash scripts/codec/run_nugget_assign_all.sh --force                  # re-run all assignments
#   bash scripts/codec/run_nugget_assign_all.sh --paradigm gen           # gen only
#   bash scripts/codec/run_nugget_assign_all.sh --paradigm rag           # rag only
#   bash scripts/codec/run_nugget_assign_all.sh --paradigm ret           # ret only
#   bash scripts/codec/run_nugget_assign_all.sh --shard 0/2              # only even-indexed configs (for splitting across GPUs)
#
# Requires Ollama running on http://localhost:11434 with GLM-4 model pulled
# Skips configs that already have assignment output files (use --force to re-run all).

MODEL="${MODEL:-glm4:32b}"
PARADIGM="${PARADIGM:-all}"
NUGGETS="${NUGGETS:-codec/nuggets/nuggets.json}"
ASSIGN_BASE="${ASSIGN_BASE:-codec/assignment}"
BATCH_SIZE="${BATCH_SIZE:-1}"
BATCH_DELAY="${BATCH_DELAY:-0}"
SHARD_INDEX=0
SHARD_TOTAL=1
FORCE=""

while [[ $# -gt 0 ]]; do
    case $1 in
        --model) MODEL="$2"; shift 2;;
        --paradigm) PARADIGM="$2"; shift 2;;
        --batch_size) BATCH_SIZE="$2"; shift 2;;
        --batch_delay) BATCH_DELAY="$2"; shift 2;;
        --nuggets) NUGGETS="$2"; shift 2;;
        --assign_base) ASSIGN_BASE="$2"; shift 2;;
        --shard) IFS='/' read -r SHARD_INDEX SHARD_TOTAL <<< "$2"; shift 2;;
        --force) FORCE="--force"; shift 1;;
        *) echo "Unknown arg: $1"; exit 1;;
    esac
done

echo "=== Nugget Assignment ==="
echo "Judge model: $MODEL"
echo "Paradigm:    $PARADIGM"
echo "Nuggets:     $NUGGETS"
echo "Shard:       ${SHARD_INDEX}/${SHARD_TOTAL}"
echo ""

# Global counter incremented once per config seen (across gen/rag/ret, in that
# order) so --shard splits the full config list into disjoint, evenly
# interleaved halves regardless of paradigm boundaries.
_shard_counter=0
should_run_shard() {
    local result=$(( _shard_counter % SHARD_TOTAL ))
    _shard_counter=$(( _shard_counter + 1 ))
    [ "$result" -eq "$SHARD_INDEX" ]
}

run_assign() {
    local paradigm="$1"
    local config="$2"
    local answer_dir="$3"
    local out_dir="${ASSIGN_BASE}/${paradigm}/${config}"

    # Count existing assignments
    local existing=0
    if [ -d "$out_dir" ]; then
        existing=$(find "$out_dir" -name "assigned_*.json" | wc -l)
    fi

    local total
    total=$(find "$answer_dir" -maxdepth 1 -name "*.json" | wc -l)

    if [ -z "$FORCE" ] && [ "$existing" -ge "$total" ] && [ "$total" -gt 0 ]; then
        echo "  SKIP $paradigm/$config ($existing/$total already done)"
        return
    fi

    echo "  RUN  $paradigm/$config ($existing/$total done, ${answer_dir})"
    for f in "$answer_dir"/*.json; do
        local topic
        topic=$(basename "$f" .json)
        if [ -z "$FORCE" ] && [ -f "${out_dir}/assigned_${topic}.json" ]; then
            continue
        fi
        python nuggetize/answer_assign.py \
            --input_path "$f" \
            --nuggets "$NUGGETS" \
            --output_dir "$out_dir" \
            --model "$MODEL" \
            --batch_size "$BATCH_SIZE" --batch_delay "$BATCH_DELAY" \
            $FORCE
    done
}

# ── Generation ───────────────────────────────────────────────────────
if [ "$PARADIGM" = "all" ] || [ "$PARADIGM" = "gen" ]; then
    echo "=== Generation ==="
    for config in $(ls codec/gen/); do
        should_run_shard || continue
        run_assign "gen" "$config" "codec/gen/$config"
    done
    echo ""
fi

# ── RAG ──────────────────────────────────────────────────────────────
if [ "$PARADIGM" = "all" ] || [ "$PARADIGM" = "rag" ]; then
    echo "=== RAG ==="
    for config in $(ls codec/rag/); do
        should_run_shard || continue
        # RAG has nested structure: codec/rag/{config}/{model}/{retrieval}/{qv}/*.json
        answer_dir=$(find "codec/rag/$config" -mindepth 3 -maxdepth 3 -type d | head -1)
        if [ -z "$answer_dir" ]; then
            echo "  WARN: no answer dir found for rag/$config"
            continue
        fi
        run_assign "rag" "$config" "$answer_dir"
    done
    echo ""
fi

# ── Retrieval ────────────────────────────────────────────────────────
if [ "$PARADIGM" = "all" ] || [ "$PARADIGM" = "ret" ]; then
    echo "=== Retrieval ==="
    for config in $(ls codec/ret/); do
        should_run_shard || continue
        run_assign "ret" "$config" "codec/ret/$config"
    done
    echo ""
fi

echo "=== Done ==="
