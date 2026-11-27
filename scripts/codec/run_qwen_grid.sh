#!/usr/bin/env bash
set -euo pipefail

# Full experimental grid for Qwen3 models via Ollama.
#   big  = qwen3:32b
#   mini = qwen3:8b
#
# Prerequisites:
#   1. Ollama running:  OLLAMA_HOST=0.0.0.0:11434 ollama serve
#   2. Models pulled:   ollama pull qwen3:32b && ollama pull qwen3:8b
#   3. Nuggets exist:   codec/nuggets/nuggets.json  (created with gpt-4o, reused)
#   4. BM25 index:      codec/index/
#
# Judge model for nugget assignment stays gpt-4o (requires OPENAI_API_KEY in .env).
# Ollama endpoint defaults to localhost:11434; override with OLLAMA_BASE_URL env var.

BIG="qwen3:32b"
MINI="qwen3:8b"
OLLAMA_PORT="${OLLAMA_PORT:-11434}"

# ─── Step 1: Generate query variants ─────────────────────────────────────────

echo "=== Step 1: Query variant generation ==="

python codec/03_gen_query_variants.py \
  --model_name "$BIG" \
  --descriptions codec/queries/descriptions.json \
  --output_dir codec/queries/variants_qwen_big

python codec/03_gen_query_variants.py \
  --model_name "$MINI" \
  --descriptions codec/queries/descriptions.json \
  --output_dir codec/queries/variants_qwen_mini

# ─── Step 2: BM25 retrieval (model-agnostic) ─────────────────────────────────

echo "=== Step 2: BM25 retrieval ==="

python codec/02_retrieve.py \
  --index codec/index \
  --queries_dir codec/queries/variants_qwen_big \
  --output_dir codec/retrieval/qwen_big \
  --top_k 5

python codec/02_retrieve.py \
  --index codec/index \
  --queries_dir codec/queries/variants_qwen_mini \
  --output_dir codec/retrieval/qwen_mini \
  --top_k 5

# ─── Step 3a: Pure generation (4 panels) ─────────────────────────────────────

echo "=== Step 3a: Gen answers ==="

python codec/07_gen_answers.py \
  --variants_dir codec/queries/variants_qwen_big \
  --output_dir codec/gen/qwen_big_big \
  --model_name "$BIG"

python codec/07_gen_answers.py \
  --variants_dir codec/queries/variants_qwen_big \
  --output_dir codec/gen/qwen_big_mini \
  --model_name "$MINI"

python codec/07_gen_answers.py \
  --variants_dir codec/queries/variants_qwen_mini \
  --output_dir codec/gen/qwen_mini_big \
  --model_name "$BIG"

python codec/07_gen_answers.py \
  --variants_dir codec/queries/variants_qwen_mini \
  --output_dir codec/gen/qwen_mini_mini \
  --model_name "$MINI"

# ─── Step 3b: Retrieval-only answers ─────────────────────────────────────────

echo "=== Step 3b: Retrieval-only answers ==="

python codec/08_prep_retrieval_answers.py \
  --retrieval_dir codec/retrieval/qwen_big \
  --output_dir codec/ret/qwen_big \
  --top_k 5

python codec/08_prep_retrieval_answers.py \
  --retrieval_dir codec/retrieval/qwen_mini \
  --output_dir codec/ret/qwen_mini \
  --top_k 5

# ─── Step 3c: RAG generation (4 panels) ──────────────────────────────────────

echo "=== Step 3c: RAG answers ==="

for f in codec/retrieval/qwen_big/*.json; do
  python src/rag_gen.py --input_path "$f" --model "$BIG" \
    --output_dir codec/rag/qwen_big_big --rank 5
done

for f in codec/retrieval/qwen_big/*.json; do
  python src/rag_gen.py --input_path "$f" --model "$MINI" \
    --output_dir codec/rag/qwen_big_mini --rank 5
done

for f in codec/retrieval/qwen_mini/*.json; do
  python src/rag_gen.py --input_path "$f" --model "$BIG" \
    --output_dir codec/rag/qwen_mini_big --rank 5
done

for f in codec/retrieval/qwen_mini/*.json; do
  python src/rag_gen.py --input_path "$f" --model "$MINI" \
    --output_dir codec/rag/qwen_mini_mini --rank 5
done

# ─── Step 4: Nugget assignment (judge=gpt-4o) ────────────────────────────────

echo "=== Step 4: Nugget assignment ==="

for f in codec/gen/qwen_big_big/*.json; do
  python nuggetize/answer_assign.py \
    --input_path "$f" --nuggets codec/nuggets/nuggets.json \
    --output_dir codec/assignment/gen/qwen_big_big --model gpt-4o \
    --batch_size 25 --batch_delay 52
done

for f in codec/gen/qwen_big_mini/*.json; do
  python nuggetize/answer_assign.py \
    --input_path "$f" --nuggets codec/nuggets/nuggets.json \
    --output_dir codec/assignment/gen/qwen_big_mini --model gpt-4o \
    --batch_size 25 --batch_delay 52
done

for f in codec/gen/qwen_mini_big/*.json; do
  python nuggetize/answer_assign.py \
    --input_path "$f" --nuggets codec/nuggets/nuggets.json \
    --output_dir codec/assignment/gen/qwen_mini_big --model gpt-4o \
    --batch_size 25 --batch_delay 52
done

for f in codec/gen/qwen_mini_mini/*.json; do
  python nuggetize/answer_assign.py \
    --input_path "$f" --nuggets codec/nuggets/nuggets.json \
    --output_dir codec/assignment/gen/qwen_mini_mini --model gpt-4o \
    --batch_size 25 --batch_delay 52
done

for f in codec/ret/qwen_big/*.json; do
  python nuggetize/answer_assign.py \
    --input_path "$f" --nuggets codec/nuggets/nuggets.json \
    --output_dir codec/assignment/ret/qwen_big --model gpt-4o \
    --batch_size 25 --batch_delay 52
done

for f in codec/ret/qwen_mini/*.json; do
  python nuggetize/answer_assign.py \
    --input_path "$f" --nuggets codec/nuggets/nuggets.json \
    --output_dir codec/assignment/ret/qwen_mini --model gpt-4o \
    --batch_size 25 --batch_delay 52
done

BIG_PATH="${BIG//:/_}"   # qwen3_32b
MINI_PATH="${MINI//:/_}" # qwen3_8b

for f in codec/rag/qwen_big_big/"$BIG_PATH"/retrieval/qwen_big/*.json; do
  python nuggetize/answer_assign.py \
    --input_path "$f" --nuggets codec/nuggets/nuggets.json \
    --output_dir codec/assignment/rag/qwen_big_big --model gpt-4o \
    --batch_size 25 --batch_delay 52
done

for f in codec/rag/qwen_big_mini/"$MINI_PATH"/retrieval/qwen_big/*.json; do
  python nuggetize/answer_assign.py \
    --input_path "$f" --nuggets codec/nuggets/nuggets.json \
    --output_dir codec/assignment/rag/qwen_big_mini --model gpt-4o \
    --batch_size 25 --batch_delay 52
done

for f in codec/rag/qwen_mini_big/"$BIG_PATH"/retrieval/qwen_mini/*.json; do
  python nuggetize/answer_assign.py \
    --input_path "$f" --nuggets codec/nuggets/nuggets.json \
    --output_dir codec/assignment/rag/qwen_mini_big --model gpt-4o \
    --batch_size 25 --batch_delay 52
done

for f in codec/rag/qwen_mini_mini/"$MINI_PATH"/retrieval/qwen_mini/*.json; do
  python nuggetize/answer_assign.py \
    --input_path "$f" --nuggets codec/nuggets/nuggets.json \
    --output_dir codec/assignment/rag/qwen_mini_mini --model gpt-4o \
    --batch_size 25 --batch_delay 52
done

# ─── Step 5: Utility metrics ─────────────────────────────────────────────────

echo "=== Step 5: Utility metrics ==="

python nuggetize/metrics.py --input_path codec/assignment/gen/qwen_big_big   --output_dir codec/metrics/gen/qwen_big_big
python nuggetize/metrics.py --input_path codec/assignment/gen/qwen_big_mini  --output_dir codec/metrics/gen/qwen_big_mini
python nuggetize/metrics.py --input_path codec/assignment/gen/qwen_mini_big  --output_dir codec/metrics/gen/qwen_mini_big
python nuggetize/metrics.py --input_path codec/assignment/gen/qwen_mini_mini --output_dir codec/metrics/gen/qwen_mini_mini
python nuggetize/metrics.py --input_path codec/assignment/ret/qwen_big       --output_dir codec/metrics/ret/qwen_big
python nuggetize/metrics.py --input_path codec/assignment/ret/qwen_mini      --output_dir codec/metrics/ret/qwen_mini
python nuggetize/metrics.py --input_path codec/assignment/rag/qwen_big_big   --output_dir codec/metrics/rag/qwen_big_big
python nuggetize/metrics.py --input_path codec/assignment/rag/qwen_big_mini  --output_dir codec/metrics/rag/qwen_big_mini
python nuggetize/metrics.py --input_path codec/assignment/rag/qwen_mini_big  --output_dir codec/metrics/rag/qwen_mini_big
python nuggetize/metrics.py --input_path codec/assignment/rag/qwen_mini_mini --output_dir codec/metrics/rag/qwen_mini_mini

# ─── Step 6: POSIX sensitivity ────────────────────────────────────────────────

echo "=== Step 6a: POSIX pairset preparation ==="

python codec/04_prep_retriever_pairsets.py \
  --retrieval_dir codec/retrieval/qwen_big \
  --output_dir codec/posix/pairs/ret/qwen_big \
  --merged_output codec/posix/pairs/ret/qwen_big_merged.json

python codec/04_prep_retriever_pairsets.py \
  --retrieval_dir codec/retrieval/qwen_mini \
  --output_dir codec/posix/pairs/ret/qwen_mini \
  --merged_output codec/posix/pairs/ret/qwen_mini_merged.json

python codec/09_prep_gen_rag_pairsets.py \
  --answer_dir codec/gen/qwen_big_big \
  --output_dir codec/posix/pairs/gen/qwen_big_big \
  --merged_output codec/posix/pairs/gen/qwen_big_big_merged.json

python codec/09_prep_gen_rag_pairsets.py \
  --answer_dir codec/gen/qwen_big_mini \
  --output_dir codec/posix/pairs/gen/qwen_big_mini \
  --merged_output codec/posix/pairs/gen/qwen_big_mini_merged.json

python codec/09_prep_gen_rag_pairsets.py \
  --answer_dir codec/gen/qwen_mini_big \
  --output_dir codec/posix/pairs/gen/qwen_mini_big \
  --merged_output codec/posix/pairs/gen/qwen_mini_big_merged.json

python codec/09_prep_gen_rag_pairsets.py \
  --answer_dir codec/gen/qwen_mini_mini \
  --output_dir codec/posix/pairs/gen/qwen_mini_mini \
  --merged_output codec/posix/pairs/gen/qwen_mini_mini_merged.json

python codec/09_prep_gen_rag_pairsets.py \
  --answer_dir codec/rag/qwen_big_big/"$BIG_PATH"/retrieval/qwen_big \
  --output_dir codec/posix/pairs/rag/qwen_big_big \
  --merged_output codec/posix/pairs/rag/qwen_big_big_merged.json

python codec/09_prep_gen_rag_pairsets.py \
  --answer_dir codec/rag/qwen_big_mini/"$MINI_PATH"/retrieval/qwen_big \
  --output_dir codec/posix/pairs/rag/qwen_big_mini \
  --merged_output codec/posix/pairs/rag/qwen_big_mini_merged.json

python codec/09_prep_gen_rag_pairsets.py \
  --answer_dir codec/rag/qwen_mini_big/"$BIG_PATH"/retrieval/qwen_mini \
  --output_dir codec/posix/pairs/rag/qwen_mini_big \
  --merged_output codec/posix/pairs/rag/qwen_mini_big_merged.json

python codec/09_prep_gen_rag_pairsets.py \
  --answer_dir codec/rag/qwen_mini_mini/"$MINI_PATH"/retrieval/qwen_mini \
  --output_dir codec/posix/pairs/rag/qwen_mini_mini \
  --merged_output codec/posix/pairs/rag/qwen_mini_mini_merged.json

echo "=== Step 6b: POSIX scoring ==="

mkdir -p codec/posix/out/ret/qwen_{big,mini}
mkdir -p codec/posix/out/gen/qwen_{big_big,big_mini,mini_big,mini_mini}
mkdir -p codec/posix/out/rag/qwen_{big_big,big_mini,mini_big,mini_mini}

PYTHONPATH=. python src/run_pairset.py codec/posix/pairs/ret/qwen_big_merged.json  codec/posix/out/ret/qwen_big/  "$OLLAMA_PORT" > codec/posix/out/ret/qwen_big/summary.json
PYTHONPATH=. python src/run_pairset.py codec/posix/pairs/ret/qwen_mini_merged.json codec/posix/out/ret/qwen_mini/ "$OLLAMA_PORT" > codec/posix/out/ret/qwen_mini/summary.json

PYTHONPATH=. python src/run_pairset.py codec/posix/pairs/gen/qwen_big_big_merged.json   codec/posix/out/gen/qwen_big_big/   "$OLLAMA_PORT" > codec/posix/out/gen/qwen_big_big/summary.json
PYTHONPATH=. python src/run_pairset.py codec/posix/pairs/gen/qwen_big_mini_merged.json  codec/posix/out/gen/qwen_big_mini/  "$OLLAMA_PORT" > codec/posix/out/gen/qwen_big_mini/summary.json
PYTHONPATH=. python src/run_pairset.py codec/posix/pairs/gen/qwen_mini_big_merged.json  codec/posix/out/gen/qwen_mini_big/  "$OLLAMA_PORT" > codec/posix/out/gen/qwen_mini_big/summary.json
PYTHONPATH=. python src/run_pairset.py codec/posix/pairs/gen/qwen_mini_mini_merged.json codec/posix/out/gen/qwen_mini_mini/ "$OLLAMA_PORT" > codec/posix/out/gen/qwen_mini_mini/summary.json

PYTHONPATH=. python src/run_pairset.py codec/posix/pairs/rag/qwen_big_big_merged.json   codec/posix/out/rag/qwen_big_big/   "$OLLAMA_PORT" > codec/posix/out/rag/qwen_big_big/summary.json
PYTHONPATH=. python src/run_pairset.py codec/posix/pairs/rag/qwen_big_mini_merged.json  codec/posix/out/rag/qwen_big_mini/  "$OLLAMA_PORT" > codec/posix/out/rag/qwen_big_mini/summary.json
PYTHONPATH=. python src/run_pairset.py codec/posix/pairs/rag/qwen_mini_big_merged.json  codec/posix/out/rag/qwen_mini_big/  "$OLLAMA_PORT" > codec/posix/out/rag/qwen_mini_big/summary.json
PYTHONPATH=. python src/run_pairset.py codec/posix/pairs/rag/qwen_mini_mini_merged.json codec/posix/out/rag/qwen_mini_mini/ "$OLLAMA_PORT" > codec/posix/out/rag/qwen_mini_mini/summary.json

echo "=== Done ==="
