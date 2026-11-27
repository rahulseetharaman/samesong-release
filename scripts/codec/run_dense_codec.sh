#!/usr/bin/env bash
set -euo pipefail

# === Step 1: Build dense index (run once) ===
# python codec/02a_dense_index.py \
#   --corpus codec/comets_documents.jsonl \
#   --output_dir codec/dense_index \
#   --model facebook/contriever-msmarco \
#   --batch_size 256

# === Step 2: Dense retrieval for both query variant panels ===

# echo "=== Dense retrieval: big variants ==="
# python codec/02b_dense_retrieve.py \
#   --index_dir codec/dense_index \
#   --corpus codec/comets_documents.jsonl \
#   --queries_dir codec/queries/variants_big \
#   --output_dir codec/retrieval/dense_big \
#   --model facebook/contriever-msmarco \
#   --top_k 5

# echo "=== Dense retrieval: mini variants ==="
# python codec/02b_dense_retrieve.py \
#   --index_dir codec/dense_index \
#   --corpus codec/comets_documents.jsonl \
#   --queries_dir codec/queries/variants_mini \
#   --output_dir codec/retrieval/dense_mini \
#   --model facebook/contriever-msmarco \
#   --top_k 5

# # === Step 3: Prep retrieval answers (for nugget assignment) ===

# echo "=== Prep retrieval answers ==="
# python codec/08_prep_retrieval_answers.py \
#   --retrieval_dir codec/retrieval/dense_big \
#   --output_dir codec/ret/dense_big \
#   --top_k 5

# python codec/08_prep_retrieval_answers.py \
#   --retrieval_dir codec/retrieval/dense_mini \
#   --output_dir codec/ret/dense_mini \
#   --top_k 5

# === Step 4: RAG generation over dense retrieval ===

echo "=== RAG: dense_big + gpt-4o ==="
for f in codec/retrieval/dense_big/*.json; do
  python src/rag_gen.py \
    --input_path "$f" \
    --model gpt-4o \
    --output_dir codec/rag/dense_big_big \
    --rank 5
done

echo "=== RAG: dense_big + gpt-4o-mini ==="
for f in codec/retrieval/dense_big/*.json; do
  python src/rag_gen.py \
    --input_path "$f" \
    --model gpt-4o-mini \
    --output_dir codec/rag/dense_big_mini \
    --rank 5
done

echo "=== RAG: dense_mini + gpt-4o ==="
for f in codec/retrieval/dense_mini/*.json; do
  python src/rag_gen.py \
    --input_path "$f" \
    --model gpt-4o \
    --output_dir codec/rag/dense_mini_big \
    --rank 5
done

echo "=== RAG: dense_mini + gpt-4o-mini ==="
for f in codec/retrieval/dense_mini/*.json; do
  python src/rag_gen.py \
    --input_path "$f" \
    --model gpt-4o-mini \
    --output_dir codec/rag/dense_mini_mini \
    --rank 5
done

echo "=== Done ==="
