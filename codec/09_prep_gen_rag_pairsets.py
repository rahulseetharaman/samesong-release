"""
Convert codec gen or RAG answer files into pairset format for run_pairset.py.
Each topic file becomes one list of {prompt, answer} pairs.

Usage:
  # Gen
  python codec/09_prep_gen_rag_pairsets.py \
    --answer_dir codec/gen/big_big \
    --output_dir codec/posix/pairs/gen/big_big \
    --merged_output codec/posix/pairs/gen/big_big_merged.json

  # RAG
  python codec/09_prep_gen_rag_pairsets.py \
    --answer_dir codec/rag/big_big/gpt-4o/retrieval/big \
    --output_dir codec/posix/pairs/rag/big_big \
    --merged_output codec/posix/pairs/rag/big_big_merged.json
"""
import json
from argparse import ArgumentParser
from pathlib import Path

parser = ArgumentParser()
parser.add_argument('--answer_dir', type=str, required=True)
parser.add_argument('--output_dir', type=str, required=True)
parser.add_argument('--merged_output', type=str, required=True)
args = parser.parse_args()

ANSWER_DIR = Path(args.answer_dir)
OUTPUT_DIR = Path(args.output_dir)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

all_pairsets = []
for answer_file in sorted(ANSWER_DIR.glob('*.json')):
    topic_id = answer_file.stem
    data = json.loads(answer_file.read_text(encoding='utf-8'))

    # RAG files may be a single dict (one response) or deeply nested lists; normalise to flat list.
    if isinstance(data, dict):
        data = [data]
    while data and isinstance(data[0], list):
        data = data[0]

    pairs = [{'prompt': item['query']['text'], 'answer': item['answer']} for item in data]

    out_path = OUTPUT_DIR / f'{topic_id}.json'
    out_path.write_text(json.dumps(pairs, indent=2, ensure_ascii=False), encoding='utf-8')
    all_pairsets.append(pairs)
    print(f'{topic_id}: {len(pairs)} pairs')

merged_path = Path(args.merged_output)
merged_path.parent.mkdir(parents=True, exist_ok=True)
merged_path.write_text(json.dumps(all_pairsets, indent=2, ensure_ascii=False), encoding='utf-8')
print(f'\nWrote {len(all_pairsets)} pairsets to {merged_path}')
