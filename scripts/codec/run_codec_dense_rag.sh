#!/bin/bash

# QV=dense_big, Ans=big
for f in codec/retrieval/dense_big/*.json; do
  python src/rag_gen.py \
    --input_path "$f" \
    --model gpt-4o \
    --output_dir codec/rag/dense_big_big \
    --rank 5 \
    --batch_size 25 --batch_delay 52
done

# QV=dense_big, Ans=mini
for f in codec/retrieval/dense_big/*.json; do
  python src/rag_gen.py \
    --input_path "$f" \
    --model gpt-4o-mini \
    --output_dir codec/rag/dense_big_mini \
    --rank 5
done

# QV=dense_mini, Ans=big
for f in codec/retrieval/dense_mini/*.json; do
  python src/rag_gen.py \
    --input_path "$f" \
    --model gpt-4o \
    --output_dir codec/rag/dense_mini_big \
    --rank 5 \
    --batch_size 25 --batch_delay 52
done

# QV=dense_mini, Ans=mini
for f in codec/retrieval/dense_mini/*.json; do
  python src/rag_gen.py \
    --input_path "$f" \
    --model gpt-4o-mini \
    --output_dir codec/rag/dense_mini_mini \
    --rank 5
done
