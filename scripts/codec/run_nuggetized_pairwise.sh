#!/usr/bin/env bash
set -euo pipefail

# Nuggetized pairwise evaluation pipeline.
#
# Step 1: Extract nuggets from gen/ret/rag outputs using glm-4.7-flashx via Z.AI
# Step 2: Pairwise comparison on the nuggetized representations
#
# Configs:
#   GPT:           big_big, big_mini, mini_big, mini_mini
#   Dense:         dense_big_big, dense_big_mini, dense_mini_big, dense_mini_mini
#   Qwen nothink:  qwen_nothink_big_big, qwen_nothink_big_mini,
#                  qwen_nothink_mini_big, qwen_nothink_mini_mini

CODEC=codec
NUGGET_OUT="${CODEC}/glm4"
PAIRWISE_OUT="${CODEC}/pairwise_nuggetized"

# ── Answer model lookup ──────────────────────────────────────────────
gpt_answer_model() {
  case "$1" in
    big)  echo "gpt-4o" ;;
    mini) echo "gpt-4o-mini" ;;
  esac
}

qwen_answer_model() {
  case "$1" in
    big)  echo "qwen3_32b" ;;
    mini) echo "qwen3_8b" ;;
  esac
}

# ── Resolve directories for a config ─────────────────────────────────
# parse_config CONFIG -> sets PREFIX, QV, ANS
parse_config() {
  local config="$1"
  local IFS='_'
  local -a parts=($config)
  local n=${#parts[@]}
  ANS="${parts[$((n-1))]}"
  QV="${parts[$((n-2))]}"
  if (( n > 2 )); then
    PREFIX=$(printf '%s_' "${parts[@]:0:$((n-2))}")
    PREFIX="${PREFIX%_}"   # strip trailing _
  else
    PREFIX=""
  fi
}

resolve_dirs() {
  local config="$1"
  parse_config "$config"

  # gen dir
  GEN_DIR="${CODEC}/gen/${config}"
  if [[ ! -d "$GEN_DIR" && -n "$PREFIX" && ! "$PREFIX" =~ ^qwen ]]; then
    GEN_DIR="${CODEC}/gen/${QV}_${ANS}"
  fi

  # ret dir
  if [[ -n "$PREFIX" ]]; then
    RET_DIR="${CODEC}/ret/${PREFIX}_${QV}"
  else
    RET_DIR="${CODEC}/ret/${QV}"
  fi

  # rag dir
  if [[ "$PREFIX" =~ ^qwen ]]; then
    local ans_model
    ans_model=$(qwen_answer_model "$ANS")
    local ret_variant="${PREFIX}_${QV}"
  else
    local ans_model
    ans_model=$(gpt_answer_model "$ANS")
    local ret_variant
    if [[ -n "$PREFIX" ]]; then
      ret_variant="${PREFIX}_${QV}"
    else
      ret_variant="${QV}"
    fi
  fi
  RAG_DIR="${CODEC}/rag/${config}/${ans_model}/retrieval/${ret_variant}"
}

# ── Run one config ───────────────────────────────────────────────────
run_config() {
  local config="$1"
  resolve_dirs "$config"

  local nug_gen="${NUGGET_OUT}/nuggets_gen_${config}.json"
  local nug_ret="${NUGGET_OUT}/nuggets_ret_${config}.json"
  local nug_rag="${NUGGET_OUT}/nuggets_rag_${config}.json"

  echo ""
  echo "============================================================"
  echo "CONFIG: ${config}"
  echo "  gen: ${GEN_DIR}"
  echo "  ret: ${RET_DIR}"
  echo "  rag: ${RAG_DIR}"
  echo "============================================================"

  # Step 1: extract nuggets
  if [[ ! -f "$nug_gen" ]]; then
    echo "[${config}] Extracting nuggets from gen..."
    python "${CODEC}/12_extract_nuggets_from_outputs.py" \
      --input_dir "$GEN_DIR" \
      --output "$nug_gen"
  else
    echo "[${config}] gen nuggets already exist, skipping."
  fi

  if [[ ! -f "$nug_ret" ]]; then
    echo "[${config}] Extracting nuggets from ret..."
    python "${CODEC}/12_extract_nuggets_from_outputs.py" \
      --input_dir "$RET_DIR" \
      --output "$nug_ret"
  else
    echo "[${config}] ret nuggets already exist, skipping."
  fi

  if [[ ! -f "$nug_rag" ]]; then
    echo "[${config}] Extracting nuggets from rag..."
    python "${CODEC}/12_extract_nuggets_from_outputs.py" \
      --input_dir "$RAG_DIR" \
      --output "$nug_rag"
  else
    echo "[${config}] rag nuggets already exist, skipping."
  fi

  # Step 2: pairwise comparison
  local pw_dir="${PAIRWISE_OUT}/${config}"
  if [[ ! -f "${pw_dir}/summary.json" ]]; then
    echo "[${config}] Running pairwise comparison..."
    python "${CODEC}/13_pairwise_nuggetized.py" \
      --nuggets_gen "$nug_gen" \
      --nuggets_ret "$nug_ret" \
      --nuggets_rag "$nug_rag" \
      --output_dir "$pw_dir" \
      --config "$config"
  else
    echo "[${config}] pairwise results already exist, skipping."
  fi
}

# ── Main ─────────────────────────────────────────────────────────────
CONFIGS=(
  # GPT (BM25)
  big_big
  big_mini
  mini_big
  mini_mini

  # Dense retrieval
  dense_big_big
  dense_big_mini
  dense_mini_big
  dense_mini_mini

  # Qwen nothink
  qwen_nothink_big_big
  qwen_nothink_big_mini
  qwen_nothink_mini_big
  qwen_nothink_mini_mini
)

echo "Nuggetized Pairwise Pipeline"
echo "Model: glm-4.7-flashx via Z.AI"
echo "Configs: ${#CONFIGS[@]}"

for config in "${CONFIGS[@]}"; do
  run_config "$config"
done

echo ""
echo "All done."
