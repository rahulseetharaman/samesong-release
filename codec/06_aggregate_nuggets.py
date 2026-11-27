"""
Aggregate per-candidate nugget files into one consolidated nuggets.json.

single_create.py outputs:
  codec/nuggets/nugget_docs/{topic}/QID_{topic}/{0..N}.json
  Each file: {"qid", "query", "nuggets": [{"text", "importance"}]}

This script merges all candidates' nuggets per topic (deduplicating by text)
and writes a single list for answer_assign.py:
  [{"qid", "query", "nuggets": [{"text", "importance"}]}, ...]

Usage:
    python codec/06_aggregate_nuggets.py
    python codec/06_aggregate_nuggets.py --nuggets_dir codec/nuggets/nugget_docs --output codec/nuggets/nuggets.json
"""
import json
from argparse import ArgumentParser
from pathlib import Path

parser = ArgumentParser()
parser.add_argument('--nuggets_dir', type=str, default='codec/nuggets/nugget_docs')
parser.add_argument('--output', type=str, default='codec/nuggets/nuggets.json')
args = parser.parse_args()

NUGGETS_DIR = Path(args.nuggets_dir)
records = []

for qid_dir in sorted(NUGGETS_DIR.rglob('QID_*')):
    if not qid_dir.is_dir():
        continue

    qid = qid_dir.name.removeprefix('QID_')
    query = None
    seen_texts = set()
    merged_nuggets = []

    for candidate_file in sorted(qid_dir.glob('*.json')):
        try:
            data = json.loads(candidate_file.read_text(encoding='utf-8'))
        except (json.JSONDecodeError, OSError):
            continue

        if query is None:
            query = data.get('query', '')

        for nugget in data.get('nuggets', []):
            text = nugget['text'].strip()
            if text not in seen_texts:
                seen_texts.add(text)
                merged_nuggets.append(nugget)

    if merged_nuggets:
        records.append({
            'qid': qid,
            'query': query,
            'nuggets': merged_nuggets,
        })

out_path = Path(args.output)
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding='utf-8')

print(f'Aggregated {len(records)} topics, {sum(len(r["nuggets"]) for r in records)} total nuggets')
print(f'Written to {out_path}')
