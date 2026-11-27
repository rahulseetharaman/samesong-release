"""
Format retrieval results as "answers" for nugget assignment.

The "answer" for each query variant is the concatenated text of the top-k
retrieved documents. This lets you evaluate how much of the nugget set
the raw retrieval covers, without any generation.

Output format matches ragnaroc so answer_assign.py can consume it directly.

Usage:
    python codec/08_prep_retrieval_answers.py \
      --retrieval_dir codec/retrieval/big \
      --output_dir codec/ret/big \
      --top_k 5
"""
import json
from argparse import ArgumentParser
from pathlib import Path

parser = ArgumentParser()
parser.add_argument('--retrieval_dir', type=str, required=True)
parser.add_argument('--output_dir', type=str, required=True)
parser.add_argument('--top_k', type=int, default=5, help='Number of docs to concatenate as the answer')
args = parser.parse_args()

OUTPUT_DIR = Path(args.output_dir)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

for retrieval_file in sorted(Path(args.retrieval_dir).glob('*.json')):
    topic_id = retrieval_file.stem
    out_path = OUTPUT_DIR / f'{topic_id}.json'
    if out_path.exists():
        print(f'Skipping {topic_id}: already done')
        continue

    data = json.loads(retrieval_file.read_text(encoding='utf-8'))
    results = []
    for item in data:
        candidates = item.get('candidates', [])[:args.top_k]
        segments = []
        for c in candidates:
            title = c.get('doc', {}).get('title', '')
            segment = c.get('doc', {}).get('segment', '')
            if title and segment:
                segments.append(f'{title}\n{segment}')
            else:
                segments.append(segment or title)

        results.append({
            'query': item['query'],
            'answer': '\n\n'.join(segments),
            'model': 'retrieval-only',
        })

    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'{topic_id}: {len(results)} retrieval answers from top-{args.top_k} docs')

print(f'\nWrote to {OUTPUT_DIR}')
