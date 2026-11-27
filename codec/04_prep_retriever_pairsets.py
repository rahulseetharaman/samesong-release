"""
Convert codec/retrieval/<topic_id>.json files into pairset format for run_pairset.py.
Each topic becomes one list of {prompt, answer} pairs (one per query variant).
Answer = concatenated top-k retrieved doc segments, truncated to max_tokens.

Output: codec/posix/retriever_pairs/<topic_id>.json  — list of [{prompt, answer}]
        codec/posix/retriever_merged.json             — list of all topic pairsets
"""
import json
from argparse import ArgumentParser
from pathlib import Path

import tiktoken

parser = ArgumentParser()
parser.add_argument('--retrieval_dir', type=str, default='codec/retrieval')
parser.add_argument('--output_dir', type=str, default='codec/posix/retriever_pairs')
parser.add_argument('--merged_output', type=str, default='codec/posix/retriever_merged.json')
parser.add_argument('--top_k', type=int, default=2)
parser.add_argument('--max_tokens', type=int, default=512)
args = parser.parse_args()

RETRIEVAL_DIR = Path(args.retrieval_dir)
OUTPUT_DIR = Path(args.output_dir)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
ENCODER = tiktoken.get_encoding('o200k_base')


def truncate(text: str, limit: int) -> str:
    tokens = ENCODER.encode(text)
    return ENCODER.decode(tokens[:limit])


all_pairsets = []
for retrieval_file in sorted(RETRIEVAL_DIR.glob('*.json')):
    topic_id = retrieval_file.stem
    data = json.loads(retrieval_file.read_text(encoding='utf-8'))

    pairs = []
    for item in data:
        contexts = item['candidates'][:args.top_k]
        combined = '/n/n/'.join(c['doc']['segment'] for c in contexts)
        pairs.append({
            'prompt': item['query']['text'],
            'answer': truncate(combined, args.max_tokens),
        })

    out_path = OUTPUT_DIR / f'{topic_id}.json'
    out_path.write_text(json.dumps(pairs, indent=2, ensure_ascii=False), encoding='utf-8')
    all_pairsets.append(pairs)
    print(f'{topic_id}: {len(pairs)} pairs')

merged_path = Path(args.merged_output)
merged_path.parent.mkdir(parents=True, exist_ok=True)
merged_path.write_text(json.dumps(all_pairsets, indent=2, ensure_ascii=False), encoding='utf-8')
print(f'\nWrote {len(all_pairsets)} pairsets to {merged_path}')
