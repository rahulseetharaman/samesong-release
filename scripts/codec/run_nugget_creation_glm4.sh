#!/usr/bin/env bash
set -euo pipefail

# Extract a SEPARATE nugget set using sammcj/glm-4-32b-0414:q6_k (served locally via
# Ollama) instead of gpt-4o. Output is kept fully separate from the gpt-4o nuggets
# (codec/nuggets/) so that set is never touched.
#
# Output: codec/glm4/nuggets/nuggets.json
#
# Usage:
#   bash scripts/codec/run_nugget_creation_glm4.sh
#
# Scope: 42 topics, ~1623 ground-truth candidate docs total (single_create.py
# processes up to 10 candidates/topic). In local testing this model took ~17s per
# doc on an RTX A6000, so full extraction is roughly 1623 * 17s =~ 7.7 hours.
# Already-completed candidates are skipped automatically on re-run, so it's safe
# to Ctrl-C and resume later.

MODEL="${MODEL:-sammcj/glm-4-32b-0414:q6_k}"
OUTPUT_DIR="codec/glm4/nuggets"
BATCH_SIZE="${BATCH_SIZE:-1}"
BATCH_DELAY="${BATCH_DELAY:-0}"

echo "=== Nugget Extraction (judge/extractor model: $MODEL) ==="

for f in codec/nugget_docs/*.json; do
  python nuggetize/single_create.py \
    --input "$f" \
    --output "$OUTPUT_DIR" \
    --model "$MODEL" \
    --batch_size "$BATCH_SIZE" --batch_delay "$BATCH_DELAY"
done

echo "=== Aggregating nuggets ==="
python codec/06_aggregate_nuggets.py \
  --nuggets_dir "$OUTPUT_DIR/nugget_docs" \
  --output "$OUTPUT_DIR/nuggets.json"

echo "=== Done. Nuggets written to $OUTPUT_DIR/nuggets.json ==="
