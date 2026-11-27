#!/usr/bin/env bash
#SBATCH --job-name=posix_llama8b
#SBATCH --partition=main
#SBATCH --gres=gpu:rtx6000ada:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --array=0-9%2
#SBATCH --output=codec/posix/logs/llama8b_%A_%a.log

# POSIX for the GPT-4o series, scored with Llama-3.1-8B instead of gemma-3-1b.
# Submit from the repo root with: sbatch scripts/codec/run_posix_llama.sh
# Adjust the #SBATCH partition/gres lines for your cluster.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"

export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
PY="${PY:-python}"
MODEL_ID=meta-llama/Llama-3.1-8B-Instruct
OLLAMA_PORT=11434
OLLAMA_HOST="${OLLAMA_HOST:-localhost}"   # ollama host serving the embedding model
SUFFIX=llama8b

CONFIGS=(
  ret:big      ret:mini
  gen:big_big  gen:big_mini  gen:mini_big  gen:mini_mini
  rag:big_big  rag:big_mini  rag:mini_big  rag:mini_mini
)

IDX=${SLURM_ARRAY_TASK_ID:-0}
KIND=${CONFIGS[$IDX]%%:*}
NAME=${CONFIGS[$IDX]##*:}

IN=codec/posix/pairs/$KIND/${NAME}_merged.json
OUT=codec/posix/out/$KIND/${NAME}_${SUFFIX}
mkdir -p "$OUT"

echo "=== $KIND/$NAME | model=$MODEL_ID | host=$(hostname) ==="
PYTHONPATH=. $PY -u src/run_pairset.py "$IN" "$OUT/" "$OLLAMA_PORT" "$MODEL_ID" "$OLLAMA_HOST" \
  | tee "$OUT/run.log"

# run_pairset prints progress and the final JSON to the same stream, so slice the
# trailing JSON object out rather than redirecting stdout wholesale.
$PY - "$OUT/run.log" "$OUT/summary.json" <<'EOF'
import json, sys
text = open(sys.argv[1], encoding='utf-8').read()
start = text.rindex('\n{') + 1          # top-level brace is the only unindented one
json.dump(json.loads(text[start:]), open(sys.argv[2], 'w'), indent=2)
print('summary written:', sys.argv[2])
EOF

echo "=== done $KIND/$NAME ==="
