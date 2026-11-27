#!/bin/bash

# Complete nugget evaluation pipeline with Prometheus2 judge
# Runs: 1) Nuggetized pairwise comparison 2) Nugget assignment 3) Nugget metrics/recall
#
# All 4 GPT series configs: big_big, big_mini, mini_big, mini_mini

set -euo pipefail

MODEL="${1:-ggozad/prometheus2:latest}"
BASE_URL="${2:-http://localhost:11434}"
PAIRWISE_OUTPUT="${3:-codec/pairwise_nuggetized_prometheus}"
NUGGET_SOURCE="${4:-codec/glm4}"
ASSIGNMENT_OUTPUT="${5:-codec/assignment_prometheus}"
METRICS_OUTPUT="${6:-codec/metrics_prometheus}"

echo "=========================================="
echo "NUGGET EVALUATION PIPELINE - Prometheus2"
echo "=========================================="
echo "Judge model: $MODEL"
echo "Base URL: $BASE_URL"
echo "Pairwise output: $PAIRWISE_OUTPUT"
echo "Nugget source: $NUGGET_SOURCE"
echo "Assignment output: $ASSIGNMENT_OUTPUT"
echo "Metrics output: $METRICS_OUTPUT"
echo ""

configs=("big_big" "big_mini" "mini_big" "mini_mini")

# ============================================
# PHASE 1: Nuggetized Pairwise Evaluation
# ============================================
echo ""
echo "============================================"
echo "PHASE 1: Nuggetized Pairwise Evaluation"
echo "============================================"
echo ""

for config in "${configs[@]}"; do
  output_dir="$PAIRWISE_OUTPUT/$config"

  echo "Running pairwise for config: $config"
  echo "  Output: $output_dir"

  python codec/13_pairwise_nuggetized.py \
    --nuggets_gen "$NUGGET_SOURCE/nuggets_gen_$config.json" \
    --nuggets_ret "$NUGGET_SOURCE/nuggets_ret_$config.json" \
    --nuggets_rag "$NUGGET_SOURCE/nuggets_rag_$config.json" \
    --output_dir "$output_dir" \
    --config "$config" \
    --model "$MODEL" \
    --base_url "$BASE_URL/v1" \
    --api_key "ollama"

  echo ""
done

# ============================================
# PHASE 2: Nugget Assignment (for metrics)
# ============================================
echo ""
echo "============================================"
echo "PHASE 2: Nugget Assignment"
echo "============================================"
echo ""

echo "Running nugget assignments with Prometheus2..."
echo ""

# Helper function to run assignment for a paradigm
run_assignment() {
  local paradigm=$1
  local input_dir=$2
  local output_dir=$3

  if [ ! -d "$input_dir" ]; then
    echo "⚠ Skipping $paradigm: input directory not found at $input_dir"
    return
  fi

  echo "  Processing $paradigm paradigm..."

  for f in "$input_dir"/*.json; do
    if [ -f "$f" ]; then
      OLLAMA_HOST="$BASE_URL" python nuggetize/answer_assign.py \
        --input_path "$f" \
        --nuggets codec/nuggets/nuggets.json \
        --output_dir "$output_dir" \
        --model "$MODEL" \
        --batch_size 5 \
        --batch_delay 1
    fi
  done
}

# Gen assignments (4 configs)
for config in "${configs[@]}"; do
  gen_input="codec/gen/$config"
  gen_output="$ASSIGNMENT_OUTPUT/gen/$config"
  run_assignment "gen/$config" "$gen_input" "$gen_output"
done

# Ret assignments (big, mini)
for variant in big mini; do
  ret_input="codec/ret/$variant"
  ret_output="$ASSIGNMENT_OUTPUT/ret/$variant"
  run_assignment "ret/$variant" "$ret_input" "$ret_output"
done

# Rag assignments (4 configs)
for config in "${configs[@]}"; do
  # RAG has nested structure: codec/rag/{config}/{model}/retrieval/{variant}
  rag_input="codec/rag/$config/gpt-4o/retrieval/big"
  rag_output="$ASSIGNMENT_OUTPUT/rag/$config"
  run_assignment "rag/$config" "$rag_input" "$rag_output"
done

echo ""

# ============================================
# PHASE 3: Nugget Metrics Calculation
# ============================================
echo ""
echo "============================================"
echo "PHASE 3: Nugget Metrics / Recall Calculation"
echo "============================================"
echo ""

echo "Calculating nugget metrics from assignments..."
echo ""

# Gen metrics (4 configs)
for config in "${configs[@]}"; do
  input_dir="$ASSIGNMENT_OUTPUT/gen/$config"
  output_dir="$METRICS_OUTPUT/gen/$config"

  if [ -d "$input_dir" ]; then
    echo "Processing metrics for gen/$config"
    python nuggetize/metrics.py \
      --input_path "$input_dir" \
      --output_dir "$output_dir" \
      --pattern "*.json"
  fi
done

# Ret metrics (big, mini)
for variant in big mini; do
  input_dir="$ASSIGNMENT_OUTPUT/ret/$variant"
  output_dir="$METRICS_OUTPUT/ret/$variant"

  if [ -d "$input_dir" ]; then
    echo "Processing metrics for ret/$variant"
    python nuggetize/metrics.py \
      --input_path "$input_dir" \
      --output_dir "$output_dir" \
      --pattern "*.json"
  fi
done

# Rag metrics (4 configs)
for config in "${configs[@]}"; do
  input_dir="$ASSIGNMENT_OUTPUT/rag/$config"
  output_dir="$METRICS_OUTPUT/rag/$config"

  if [ -d "$input_dir" ]; then
    echo "Processing metrics for rag/$config"
    python nuggetize/metrics.py \
      --input_path "$input_dir" \
      --output_dir "$output_dir" \
      --pattern "*.json"
  fi
done

echo ""

echo "=========================================="
echo "✓ Nugget evaluation pipeline complete!"
echo "=========================================="
echo ""
echo "Results saved to:"
echo "  Pairwise:    $PAIRWISE_OUTPUT/"
echo "  Assignments: $ASSIGNMENT_OUTPUT/"
echo "  Metrics:     $METRICS_OUTPUT/"
echo ""
