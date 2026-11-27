#!/usr/bin/env bash
set -euo pipefail

OLLAMA_PORT="${1:-11434}"

# 6a — Prepare pairsets

echo "=== 6a: Preparing retrieval pairsets ==="
python codec/04_prep_retriever_pairsets.py \
  --retrieval_dir codec/retrieval/big \
  --output_dir codec/posix/pairs/ret/big \
  --merged_output codec/posix/pairs/ret/big_merged.json

python codec/04_prep_retriever_pairsets.py \
  --retrieval_dir codec/retrieval/mini \
  --output_dir codec/posix/pairs/ret/mini \
  --merged_output codec/posix/pairs/ret/mini_merged.json

echo "=== 6a: Preparing gen pairsets ==="
python codec/09_prep_gen_rag_pairsets.py \
  --answer_dir codec/gen/big_big \
  --output_dir codec/posix/pairs/gen/big_big \
  --merged_output codec/posix/pairs/gen/big_big_merged.json

python codec/09_prep_gen_rag_pairsets.py \
  --answer_dir codec/gen/big_mini \
  --output_dir codec/posix/pairs/gen/big_mini \
  --merged_output codec/posix/pairs/gen/big_mini_merged.json

python codec/09_prep_gen_rag_pairsets.py \
  --answer_dir codec/gen/mini_big \
  --output_dir codec/posix/pairs/gen/mini_big \
  --merged_output codec/posix/pairs/gen/mini_big_merged.json

python codec/09_prep_gen_rag_pairsets.py \
  --answer_dir codec/gen/mini_mini \
  --output_dir codec/posix/pairs/gen/mini_mini \
  --merged_output codec/posix/pairs/gen/mini_mini_merged.json

echo "=== 6a: Preparing RAG pairsets ==="
python codec/09_prep_gen_rag_pairsets.py \
  --answer_dir codec/rag/big_big/gpt-4o/retrieval/big \
  --output_dir codec/posix/pairs/rag/big_big \
  --merged_output codec/posix/pairs/rag/big_big_merged.json

python codec/09_prep_gen_rag_pairsets.py \
  --answer_dir codec/rag/big_mini/gpt-4o-mini/retrieval/big \
  --output_dir codec/posix/pairs/rag/big_mini \
  --merged_output codec/posix/pairs/rag/big_mini_merged.json

python codec/09_prep_gen_rag_pairsets.py \
  --answer_dir codec/rag/mini_big/gpt-4o/retrieval/mini \
  --output_dir codec/posix/pairs/rag/mini_big \
  --merged_output codec/posix/pairs/rag/mini_big_merged.json

python codec/09_prep_gen_rag_pairsets.py \
  --answer_dir codec/rag/mini_mini/gpt-4o-mini/retrieval/mini \
  --output_dir codec/posix/pairs/rag/mini_mini \
  --merged_output codec/posix/pairs/rag/mini_mini_merged.json

# 6b — POSIX Retrieval

echo "=== 6b: POSIX — Retrieval ==="
mkdir -p codec/posix/out/ret/big
mkdir -p codec/posix/out/ret/mini
PYTHONPATH=. python src/run_pairset.py codec/posix/pairs/ret/big_merged.json  codec/posix/out/ret/big/  "$OLLAMA_PORT" > codec/posix/out/ret/big/summary.json
PYTHONPATH=. python src/run_pairset.py codec/posix/pairs/ret/mini_merged.json codec/posix/out/ret/mini/ "$OLLAMA_PORT" > codec/posix/out/ret/mini/summary.json

# 6c — POSIX Gen

echo "=== 6c: POSIX — Gen ==="
mkdir -p codec/posix/out/gen/big_big
mkdir -p codec/posix/out/gen/big_mini
mkdir -p codec/posix/out/gen/mini_big
mkdir -p codec/posix/out/gen/mini_mini
PYTHONPATH=. python src/run_pairset.py codec/posix/pairs/gen/big_big_merged.json   codec/posix/out/gen/big_big/   "$OLLAMA_PORT" > codec/posix/out/gen/big_big/summary.json
PYTHONPATH=. python src/run_pairset.py codec/posix/pairs/gen/big_mini_merged.json  codec/posix/out/gen/big_mini/  "$OLLAMA_PORT" > codec/posix/out/gen/big_mini/summary.json
PYTHONPATH=. python src/run_pairset.py codec/posix/pairs/gen/mini_big_merged.json  codec/posix/out/gen/mini_big/  "$OLLAMA_PORT" > codec/posix/out/gen/mini_big/summary.json
PYTHONPATH=. python src/run_pairset.py codec/posix/pairs/gen/mini_mini_merged.json codec/posix/out/gen/mini_mini/ "$OLLAMA_PORT" > codec/posix/out/gen/mini_mini/summary.json

# 6d — POSIX RAG

echo "=== 6d: POSIX — RAG ==="
mkdir -p codec/posix/out/rag/big_big
mkdir -p codec/posix/out/rag/big_mini
mkdir -p codec/posix/out/rag/mini_big
mkdir -p codec/posix/out/rag/mini_mini
PYTHONPATH=. python src/run_pairset.py codec/posix/pairs/rag/big_big_merged.json   codec/posix/out/rag/big_big/   "$OLLAMA_PORT" > codec/posix/out/rag/big_big/summary.json
PYTHONPATH=. python src/run_pairset.py codec/posix/pairs/rag/big_mini_merged.json  codec/posix/out/rag/big_mini/  "$OLLAMA_PORT" > codec/posix/out/rag/big_mini/summary.json
PYTHONPATH=. python src/run_pairset.py codec/posix/pairs/rag/mini_big_merged.json  codec/posix/out/rag/mini_big/  "$OLLAMA_PORT" > codec/posix/out/rag/mini_big/summary.json
PYTHONPATH=. python src/run_pairset.py codec/posix/pairs/rag/mini_mini_merged.json codec/posix/out/rag/mini_mini/ "$OLLAMA_PORT" > codec/posix/out/rag/mini_mini/summary.json

echo "=== Done ==="
