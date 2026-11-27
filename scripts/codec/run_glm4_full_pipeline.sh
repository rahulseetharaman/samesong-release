#!/usr/bin/env bash
set -euo pipefail

# Full nugget extraction + evaluation pipeline using sammcj/glm-4-32b-0414:q6_k
# (served locally via Ollama, http://localhost:11434) instead of gpt-4o.
#
# Everything is written under codec/glm4/ so the existing gpt-4o-derived
# codec/nuggets/ and codec/assignment/ are left untouched.
#
# This re-judges EVERY panel in codec/gen, codec/ret, codec/rag (including the
# ones already judged by gpt-4o), plus a fresh nugget extraction pass.
#
# Scope / rough timing (measured on a single RTX A6000; two are available and
# can be used to run separate paradigms in parallel by pointing OLLAMA_BASE_URL
# at a second `ollama serve` instance on another port):
#   - Extraction:  ~1623 candidate docs  x ~17s/doc   =~  7.7 hours
#   - Assignment:  ~47 panels x 42 topics x ~10 answers/topic, and each
#     assignment call scores ALL nuggets for that topic at once (topics have
#     ~40-100+ nuggets each) so calls are slower than extraction -- budget
#     multiple DAYS for the full assignment sweep. Both steps are resumable:
#     already-completed files/candidates are skipped automatically on re-run,
#     so it's safe to stop and restart.
#
# Usage:
#   bash scripts/codec/run_glm4_full_pipeline.sh                # all 3 stages
#   bash scripts/codec/run_glm4_full_pipeline.sh --skip-extract # reuse existing codec/glm4/nuggets
#   bash scripts/codec/run_glm4_full_pipeline.sh --only extract|assign|metrics

MODEL="${MODEL:-sammcj/glm-4-32b-0414:q6_k}"
STAGE="all"

while [[ $# -gt 0 ]]; do
    case $1 in
        --skip-extract) STAGE="assign+metrics"; shift;;
        --only) STAGE="$2"; shift 2;;
        --model) MODEL="$2"; shift 2;;
        *) echo "Unknown arg: $1"; exit 1;;
    esac
done

run_extract() {
    echo "########## Stage 1/3: Nugget extraction ##########"
    MODEL="$MODEL" bash scripts/codec/run_nugget_creation_glm4.sh
}

run_assign() {
    echo "########## Stage 2/3: Nugget assignment (all panels) ##########"
    bash scripts/codec/run_nugget_assign_all.sh \
        --model "$MODEL" \
        --paradigm all \
        --nuggets codec/glm4/nuggets/nuggets.json \
        --assign_base codec/glm4/assignment
}

run_metrics() {
    echo "########## Stage 3/3: Metrics ##########"
    bash scripts/codec/run_metrics_glm4.sh
}

case "$STAGE" in
    all) run_extract; run_assign; run_metrics;;
    assign+metrics) run_assign; run_metrics;;
    extract) run_extract;;
    assign) run_assign;;
    metrics) run_metrics;;
    *) echo "Unknown --only value: $STAGE"; exit 1;;
esac

echo "=== Full GLM-4 pipeline done ==="
