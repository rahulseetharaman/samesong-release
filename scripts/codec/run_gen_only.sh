#!/bin/bash

python codec/07_gen_answers.py \
  --variants_dir codec/queries/variants_big \
  --output_dir codec/gen/big_big \
  --model_name gpt-4o \
  --batch_size 25 --batch_delay 52

# QV=big, Ans=mini
python codec/07_gen_answers.py \
  --variants_dir codec/queries/variants_big \
  --output_dir codec/gen/big_mini \
  --model_name gpt-4o-mini

# QV=mini, Ans=big
python codec/07_gen_answers.py \
  --variants_dir codec/queries/variants_mini \
  --output_dir codec/gen/mini_big \
  --model_name gpt-4o \
  --batch_size 25 --batch_delay 52

# QV=mini, Ans=mini
python codec/07_gen_answers.py \
  --variants_dir codec/queries/variants_mini \
  --output_dir codec/gen/mini_mini \
  --model_name gpt-4o-mini