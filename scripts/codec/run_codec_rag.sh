#!/bin/bash

# QV=big, Ans=big
for f in codec/retrieval/big/*.json; do
  python src/rag_gen.py \
    --input_path "$f" \
    --model gpt-4o \
    --output_dir codec/rag/big_big \
    --rank 5
done

# QV=big, Ans=mini
for f in codec/retrieval/big/*.json; do
  python src/rag_gen.py \
    --input_path "$f" \
    --model gpt-4o-mini \
    --output_dir codec/rag/big_mini \
    --rank 5
done

# QV=mini, Ans=big
for f in codec/retrieval/mini/*.json; do
  python src/rag_gen.py \
    --input_path "$f" \
    --model gpt-4o \
    --output_dir codec/rag/mini_big \
    --rank 5
done

# QV=mini, Ans=mini
for f in codec/retrieval/mini/*.json; do
  python src/rag_gen.py \
    --input_path "$f" \
    --model gpt-4o-mini \
    --output_dir codec/rag/mini_mini \
    --rank 5
done