#!/usr/bin/env bash
set -euo pipefail

# Qwen3 grid with thinking mode DISABLED (/no_think prefix).
# Mirrors run_qwen_grid.sh exactly, but all output dirs use "qwen_nothink_"
# and every generation call passes --no-think.
# Nugget-based evaluation (assignment + metrics) is skipped; only POSIX is computed.
#
# Prerequisites: same as run_qwen_grid.sh (Ollama running, models pulled, etc.)

BIG="qwen3:32b"
MINI="qwen3:8b"
OLLAMA_PORT="${OLLAMA_PORT:-11434}"
NT="--no-think"

# # ─── Step 1: Generate query variants ─────────────────────────────────────────

# echo "=== Step 1: Query variant generation (no-think) ==="

# python codec/03_gen_query_variants.py \
#   --model_name "$BIG" \
#   --descriptions codec/queries/descriptions.json \
#   --output_dir codec/queries/variants_qwen_nothink_big \
#   $NT

# python codec/03_gen_query_variants.py \
#   --model_name "$MINI" \
#   --descriptions codec/queries/descriptions.json \
#   --output_dir codec/queries/variants_qwen_nothink_mini \
#   $NT

# # ─── Step 2: BM25 retrieval (model-agnostic) ─────────────────────────────────

# echo "=== Step 2: BM25 retrieval ==="

# python codec/02_retrieve.py \
#   --index codec/index \
#   --queries_dir codec/queries/variants_qwen_nothink_big \
#   --output_dir codec/retrieval/qwen_nothink_big \
#   --top_k 5

# python codec/02_retrieve.py \
#   --index codec/index \
#   --queries_dir codec/queries/variants_qwen_nothink_mini \
#   --output_dir codec/retrieval/qwen_nothink_mini \
#   --top_k 5

# # ─── Step 3a: Pure generation (4 panels) ─────────────────────────────────────

# echo "=== Step 3a: Gen answers (no-think) ==="

# python codec/07_gen_answers.py \
#   --variants_dir codec/queries/variants_qwen_nothink_big \
#   --output_dir codec/gen/qwen_nothink_big_big \
#   --model_name "$BIG" $NT

# python codec/07_gen_answers.py \
#   --variants_dir codec/queries/variants_qwen_nothink_big \
#   --output_dir codec/gen/qwen_nothink_big_mini \
#   --model_name "$MINI" $NT

# python codec/07_gen_answers.py \
#   --variants_dir codec/queries/variants_qwen_nothink_mini \
#   --output_dir codec/gen/qwen_nothink_mini_big \
#   --model_name "$BIG" $NT

# python codec/07_gen_answers.py \
#   --variants_dir codec/queries/variants_qwen_nothink_mini \
#   --output_dir codec/gen/qwen_nothink_mini_mini \
#   --model_name "$MINI" $NT

# # ─── Step 3b: Retrieval-only answers ─────────────────────────────────────────

# echo "=== Step 3b: Retrieval-only answers ==="

# python codec/08_prep_retrieval_answers.py \
#   --retrieval_dir codec/retrieval/qwen_nothink_big \
#   --output_dir codec/ret/qwen_nothink_big \
#   --top_k 5

# python codec/08_prep_retrieval_answers.py \
#   --retrieval_dir codec/retrieval/qwen_nothink_mini \
#   --output_dir codec/ret/qwen_nothink_mini \
#   --top_k 5

# # ─── Step 3c: RAG generation (4 panels) ──────────────────────────────────────

# echo "=== Step 3c: RAG answers (no-think) ==="

# for f in codec/retrieval/qwen_nothink_big/*.json; do
#   python src/rag_gen.py --input_path "$f" --model "$BIG" \
#     --output_dir codec/rag/qwen_nothink_big_big --rank 5 $NT
# done

# for f in codec/retrieval/qwen_nothink_big/*.json; do
#   python src/rag_gen.py --input_path "$f" --model "$MINI" \
#     --output_dir codec/rag/qwen_nothink_big_mini --rank 5 $NT
# done

# for f in codec/retrieval/qwen_nothink_mini/*.json; do
#   python src/rag_gen.py --input_path "$f" --model "$BIG" \
#     --output_dir codec/rag/qwen_nothink_mini_big --rank 5 $NT
# done

# for f in codec/retrieval/qwen_nothink_mini/*.json; do
#   python src/rag_gen.py --input_path "$f" --model "$MINI" \
#     --output_dir codec/rag/qwen_nothink_mini_mini --rank 5 $NT
# done

# # ─── Step 4: POSIX sensitivity ────────────────────────────────────────────────

# echo "=== Step 4a: POSIX pairset preparation ==="

# BIG_PATH="${BIG//:/_}"   # qwen3_32b
# MINI_PATH="${MINI//:/_}" # qwen3_8b

# python codec/04_prep_retriever_pairsets.py \
#   --retrieval_dir codec/retrieval/qwen_nothink_big \
#   --output_dir codec/posix/pairs/ret/qwen_nothink_big \
#   --merged_output codec/posix/pairs/ret/qwen_nothink_big_merged.json

# python codec/04_prep_retriever_pairsets.py \
#   --retrieval_dir codec/retrieval/qwen_nothink_mini \
#   --output_dir codec/posix/pairs/ret/qwen_nothink_mini \
#   --merged_output codec/posix/pairs/ret/qwen_nothink_mini_merged.json

# python codec/09_prep_gen_rag_pairsets.py \
#   --answer_dir codec/gen/qwen_nothink_big_big \
#   --output_dir codec/posix/pairs/gen/qwen_nothink_big_big \
#   --merged_output codec/posix/pairs/gen/qwen_nothink_big_big_merged.json

# python codec/09_prep_gen_rag_pairsets.py \
#   --answer_dir codec/gen/qwen_nothink_big_mini \
#   --output_dir codec/posix/pairs/gen/qwen_nothink_big_mini \
#   --merged_output codec/posix/pairs/gen/qwen_nothink_big_mini_merged.json

# python codec/09_prep_gen_rag_pairsets.py \
#   --answer_dir codec/gen/qwen_nothink_mini_big \
#   --output_dir codec/posix/pairs/gen/qwen_nothink_mini_big \
#   --merged_output codec/posix/pairs/gen/qwen_nothink_mini_big_merged.json

# python codec/09_prep_gen_rag_pairsets.py \
#   --answer_dir codec/gen/qwen_nothink_mini_mini \
#   --output_dir codec/posix/pairs/gen/qwen_nothink_mini_mini \
#   --merged_output codec/posix/pairs/gen/qwen_nothink_mini_mini_merged.json

# python codec/09_prep_gen_rag_pairsets.py \
#   --answer_dir codec/rag/qwen_nothink_big_big/"$BIG_PATH"/retrieval/qwen_nothink_big \
#   --output_dir codec/posix/pairs/rag/qwen_nothink_big_big \
#   --merged_output codec/posix/pairs/rag/qwen_nothink_big_big_merged.json

# python codec/09_prep_gen_rag_pairsets.py \
#   --answer_dir codec/rag/qwen_nothink_big_mini/"$MINI_PATH"/retrieval/qwen_nothink_big \
#   --output_dir codec/posix/pairs/rag/qwen_nothink_big_mini \
#   --merged_output codec/posix/pairs/rag/qwen_nothink_big_mini_merged.json

# python codec/09_prep_gen_rag_pairsets.py \
#   --answer_dir codec/rag/qwen_nothink_mini_big/"$BIG_PATH"/retrieval/qwen_nothink_mini \
#   --output_dir codec/posix/pairs/rag/qwen_nothink_mini_big \
#   --merged_output codec/posix/pairs/rag/qwen_nothink_mini_big_merged.json

# python codec/09_prep_gen_rag_pairsets.py \
#   --answer_dir codec/rag/qwen_nothink_mini_mini/"$MINI_PATH"/retrieval/qwen_nothink_mini \
#   --output_dir codec/posix/pairs/rag/qwen_nothink_mini_mini \
#   --merged_output codec/posix/pairs/rag/qwen_nothink_mini_mini_merged.json

echo "=== Step 4b: POSIX scoring ==="

mkdir -p codec/posix/out/ret/qwen_nothink_{big,mini}
mkdir -p codec/posix/out/gen/qwen_nothink_{big_big,big_mini,mini_big,mini_mini}
mkdir -p codec/posix/out/rag/qwen_nothink_{big_big,big_mini,mini_big,mini_mini}

PYTHONPATH=. python src/run_pairset.py codec/posix/pairs/ret/qwen_nothink_big_merged.json  codec/posix/out/ret/qwen_nothink_big/  "$OLLAMA_PORT" > codec/posix/out/ret/qwen_nothink_big/summary.json
PYTHONPATH=. python src/run_pairset.py codec/posix/pairs/ret/qwen_nothink_mini_merged.json codec/posix/out/ret/qwen_nothink_mini/ "$OLLAMA_PORT" > codec/posix/out/ret/qwen_nothink_mini/summary.json

PYTHONPATH=. python src/run_pairset.py codec/posix/pairs/gen/qwen_nothink_big_big_merged.json   codec/posix/out/gen/qwen_nothink_big_big/   "$OLLAMA_PORT" > codec/posix/out/gen/qwen_nothink_big_big/summary.json
PYTHONPATH=. python src/run_pairset.py codec/posix/pairs/gen/qwen_nothink_big_mini_merged.json  codec/posix/out/gen/qwen_nothink_big_mini/  "$OLLAMA_PORT" > codec/posix/out/gen/qwen_nothink_big_mini/summary.json
PYTHONPATH=. python src/run_pairset.py codec/posix/pairs/gen/qwen_nothink_mini_big_merged.json  codec/posix/out/gen/qwen_nothink_mini_big/  "$OLLAMA_PORT" > codec/posix/out/gen/qwen_nothink_mini_big/summary.json
PYTHONPATH=. python src/run_pairset.py codec/posix/pairs/gen/qwen_nothink_mini_mini_merged.json codec/posix/out/gen/qwen_nothink_mini_mini/ "$OLLAMA_PORT" > codec/posix/out/gen/qwen_nothink_mini_mini/summary.json

PYTHONPATH=. python src/run_pairset.py codec/posix/pairs/rag/qwen_nothink_big_big_merged.json   codec/posix/out/rag/qwen_nothink_big_big/   "$OLLAMA_PORT" > codec/posix/out/rag/qwen_nothink_big_big/summary.json
PYTHONPATH=. python src/run_pairset.py codec/posix/pairs/rag/qwen_nothink_big_mini_merged.json  codec/posix/out/rag/qwen_nothink_big_mini/  "$OLLAMA_PORT" > codec/posix/out/rag/qwen_nothink_big_mini/summary.json
PYTHONPATH=. python src/run_pairset.py codec/posix/pairs/rag/qwen_nothink_mini_big_merged.json  codec/posix/out/rag/qwen_nothink_mini_big/  "$OLLAMA_PORT" > codec/posix/out/rag/qwen_nothink_mini_big/summary.json
PYTHONPATH=. python src/run_pairset.py codec/posix/pairs/rag/qwen_nothink_mini_mini_merged.json codec/posix/out/rag/qwen_nothink_mini_mini/ "$OLLAMA_PORT" > codec/posix/out/rag/qwen_nothink_mini_mini/summary.json

echo "=== Done ==="
