#!/bin/bash

# Pairwise preference evaluation on nuggetized outputs using Prometheus2 judge
# Compares nuggetized representations of gen/ret/rag paradigms
# Uses PRP allpairs ranking with Ollama backend (ggozad/prometheus2)
#
# Evaluates all 4 GPT series configs:
#   - big_big
#   - big_mini
#   - mini_big
#   - mini_mini

MODEL="${1:-ggozad/prometheus2:latest}"
BASE_URL="${2:-http://localhost:11434/v1}"
OUTPUT_BASE="${3:-codec/pairwise_nuggetized_prometheus}"
NUGGET_SOURCE="${4:-codec/glm4}"

echo "=========================================="
echo "Nugget Pairwise Eval with Prometheus2"
echo "=========================================="
echo "Judge model: $MODEL"
echo "Base URL: $BASE_URL"
echo "Output base: $OUTPUT_BASE"
echo "Nugget source: $NUGGET_SOURCE"
echo ""

# Run all 4 GPT series configs
for config in big_big big_mini mini_big mini_mini; do
  output_dir="$OUTPUT_BASE/$config"

  echo "Running config: $config"
  echo "  Output: $output_dir"

  python codec/13_pairwise_nuggetized.py \
    --nuggets_gen "$NUGGET_SOURCE/nuggets_gen_$config.json" \
    --nuggets_ret "$NUGGET_SOURCE/nuggets_ret_$config.json" \
    --nuggets_rag "$NUGGET_SOURCE/nuggets_rag_$config.json" \
    --output_dir "$output_dir" \
    --config "$config" \
    --model "$MODEL" \
    --base_url "$BASE_URL" \
    --api_key "ollama"

  echo ""
done

echo "=========================================="
echo "All nugget evaluations complete!"
echo "Results saved to: $OUTPUT_BASE/"
echo "=========================================="
