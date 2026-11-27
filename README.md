# The Same Song Sung Differently

Code for comparing retrieval, direct generation and RAG under query variants on CODEC and TREC Web Track 2009/2012.

## Setup

Requires Python 3.10+ and Java 21 (for Pyserini).

```bash
git clone https://github.com/rahulseetharaman/samesong-release.git
cd samesong-release
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env      # fill in the API keys you need
```

Local models are served with [Ollama](https://ollama.com):

```bash
ollama serve &
ollama pull qwen3:8b && ollama pull qwen3:32b            # Qwen3 generators
ollama pull sammcj/glm-4-32b-0414:q6_k                   # nugget assignment judge
ollama pull ggozad/prometheus2                           # second pairwise judge
ollama pull embeddinggemma:300m-qat-q4_0                 # POSIX embeddings
```

Run every command from the repository root.

## CODEC pipeline

```bash
# 0. Topics and descriptions
python codec/01_export_topics.py

# 1. Query variants (repeat with gpt-4o-mini -> variants_mini)
python codec/03_gen_query_variants.py --model_name gpt-4o \
  --descriptions codec/queries/descriptions.json --output_dir codec/queries/variants_big

# 2. Retrieval, top-5 (BM25 index of the CODEC corpus at codec/index)
python codec/02_retrieve.py --index codec/index \
  --queries_dir codec/queries/variants_big --output_dir codec/retrieval/big --top_k 5
bash scripts/codec/run_dense_codec.sh                  # optional: Contriever

# 3. Direct generation, RAG, retrieval outputs
bash scripts/codec/run_gen_only.sh
bash scripts/codec/run_codec_rag.sh
python codec/08_prep_retrieval_answers.py --retrieval_dir codec/retrieval/big \
  --output_dir codec/ret/big --top_k 5

# 4. Gold nuggets and nugget assignment
python codec/05_prep_nugget_docs.py
bash scripts/codec/run_nugget_creation.sh
python codec/06_aggregate_nuggets.py
bash scripts/codec/run_nugget_assign_all.sh --model sammcj/glm-4-32b-0414:q6_k --paradigm all

# 5. Nuggetized pairwise preference
bash scripts/codec/run_nuggetized_pairwise.sh
bash scripts/codec/run_nugget_pairwise_prometheus.sh   # optional: Prometheus-2 judge

# 6. POSIX sensitivity
bash scripts/codec/run_posix_codec.sh
sbatch scripts/codec/run_posix_llama.sh                # optional: Llama-3.1-8B scorer (Slurm)

# 7. Tables and plots
python codec/export_results.py
python make_paper_tables.py
python codec/analyze_codec.py
```

Qwen3 configurations: `bash scripts/codec/run_qwen_nothink_grid.sh`.

## TREC Web Track pipeline

Place the TREC generation, RAG and retrieval records under `data/trec_web/`, then:

```bash
bash scripts/trec/run_pairwise_clueweb.sh
python scripts/trec/trec_posix_summary.py
```

## Query-variant validation

```bash
python validation/validate_with_human_control.py
python codec/qd_pair_correlation.py
```
