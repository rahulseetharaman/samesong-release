"""
Aggregate per-doc nuggets into per-set nuggets files for ClueWeb.

single_create.py outputs per-doc nuggets at:
  {output_dir}/{track}/set_XX/QID_{topic}/0.json, 1.json, ...

This script merges all candidate-doc nuggets per topic, deduplicates, and
writes a per-set nuggets file compatible with answer_assign.py:
  {output_dir}/nuggets_per_set/set_XX.json

Each set file contains 10 entries (one per variant qid 1-10), all sharing the
same topic-level nuggets. This allows answer_assign.py to match by qid since
ClueWeb answer files use variant numbers (1-10) as qid.

Also writes a combined topic-level nuggets.json for reference.

Usage:
    python scripts/clueweb/aggregate_clueweb_nuggets.py \\
        --nuggets_dir Query_variant_sensitivity/data/glm4_nuggets/cw09 \\
        --descriptions Query_variant_sensitivity/data/description/cw09.json \\
        --num_variants 10
"""
import json
from argparse import ArgumentParser
from pathlib import Path

parser = ArgumentParser()
parser.add_argument('--nuggets_dir', type=str, required=True,
                    help='Directory with per-doc nuggets from single_create.py')
parser.add_argument('--descriptions', type=str, required=True,
                    help='Path to description JSON (cw09.json or cw12.json)')
parser.add_argument('--num_variants', type=int, default=10,
                    help='Number of query variants per topic')
parser.add_argument('--output_dir', type=str, default=None,
                    help='Output dir (default: {nuggets_dir}/nuggets_per_set)')
args = parser.parse_args()

NUGGETS_DIR = Path(args.nuggets_dir)
OUTPUT_DIR = Path(args.output_dir) if args.output_dir else NUGGETS_DIR / 'nuggets_per_set'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

descriptions = json.loads(Path(args.descriptions).read_text(encoding='utf-8'))
desc_by_number = {d['number']: d['description'] for d in descriptions}

topic_nuggets = {}

for qid_dir in sorted(NUGGETS_DIR.rglob('QID_*')):
    if not qid_dir.is_dir():
        continue

    qid = qid_dir.name.removeprefix('QID_')
    query = None
    seen_texts = set()
    merged = []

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
                merged.append(nugget)

    if merged:
        topic_nuggets[qid] = {
            'qid': qid,
            'query': query or desc_by_number.get(int(qid), ''),
            'nuggets': merged,
        }

combined = sorted(topic_nuggets.values(), key=lambda x: int(x['qid']))
combined_path = NUGGETS_DIR / 'nuggets.json'
combined_path.write_text(json.dumps(combined, indent=2, ensure_ascii=False), encoding='utf-8')
print(f'Topic-level: {len(combined)} topics, '
      f'{sum(len(t["nuggets"]) for t in combined)} total nuggets -> {combined_path}')

for topic in combined:
    topic_num = topic['qid']
    expanded = []
    for variant_qid in range(1, args.num_variants + 1):
        expanded.append({
            'qid': variant_qid,
            'query': topic['query'],
            'nuggets': topic['nuggets'],
        })

    set_path = OUTPUT_DIR / f'set_{topic_num}.json'
    set_path.write_text(json.dumps(expanded, indent=2, ensure_ascii=False), encoding='utf-8')

print(f'Per-set:     {len(combined)} files ({args.num_variants} variants each) -> {OUTPUT_DIR}/')
