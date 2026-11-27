#!/bin/bash
# Run pairwise preference evaluation for all ClueWeb configs.
#
# Usage:
#   # With OpenAI (gpt-4o judge, matching CODEC pairwise):
#   bash scripts/run_pairwise_clueweb.sh
#
#   # With Ollama (local model):
#   bash scripts/run_pairwise_clueweb.sh --model qwen3:8b --base_url http://localhost:11434/v1
#
# Requires: OPENAI_API_KEY env var (for OpenAI backend)
# Data root: data/trec_web (override with --data_root)

set -euo pipefail

MODEL="${MODEL:-gpt-4o}"
BASE_URL="${BASE_URL:-https://us.api.openai.com/v1}"
DATA_ROOT="${DATA_ROOT:-data/trec_web}"
OUTPUT_DIR="${OUTPUT_DIR:-codec/pairwise_clueweb}"

# Parse CLI overrides
while [[ $# -gt 0 ]]; do
    case $1 in
        --model) MODEL="$2"; shift 2;;
        --base_url) BASE_URL="$2"; shift 2;;
        --data_root) DATA_ROOT="$2"; shift 2;;
        --output_dir) OUTPUT_DIR="$2"; shift 2;;
        *) echo "Unknown arg: $1"; exit 1;;
    esac
done

CONFIGS=(
    cw09_mini_mini
    cw09_mini_big
    cw09_big_mini
    cw09_big_big
    cw12_mini_mini
    cw12_mini_big
    cw12_big_mini
    cw12_big_big
)

echo "=== Pairwise ClueWeb Evaluation ==="
echo "Model:     $MODEL"
echo "Base URL:  $BASE_URL"
echo "Data root: $DATA_ROOT"
echo "Output:    $OUTPUT_DIR"
echo "Configs:   ${CONFIGS[*]}"
echo ""

for config in "${CONFIGS[@]}"; do
    echo "=========================================="
    echo "Running config: $config"
    echo "=========================================="
    python codec/11_pairwise_clueweb.py \
        --config "$config" \
        --model "$MODEL" \
        --base_url "$BASE_URL" \
        --data_root "$DATA_ROOT" \
        --output_dir "$OUTPUT_DIR"
    echo ""
done

echo "=== All configs complete ==="
echo "Results in: $OUTPUT_DIR"
