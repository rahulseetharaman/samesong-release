"""
Export CODEC topics to the TSV format used by gen_query.py,
and export guidelines (descriptions) for query variant generation.
"""
import json
from pathlib import Path

import ir_datasets

OUT_DIR = Path(__file__).parent / 'queries'
OUT_DIR.mkdir(exist_ok=True)

ds = ir_datasets.load('codec')
topics = list(ds.queries_iter())

# Write one TSV per topic (matching paper's data/gen_queries_tsv format)
for topic in topics:
    tsv_path = OUT_DIR / f'{topic.query_id}.tsv'
    # Single-row TSV: number \t query text (will be expanded by gen_query.py)
    tsv_path.write_text(f'1\t{topic.query}\n', encoding='utf-8')

# Write descriptions JSON for gen_query.py (matches po6/gen_query.py --input_file format)
descriptions = [
    {'number': t.query_id, 'description': t.guidelines}
    for t in topics
]
desc_path = OUT_DIR / 'descriptions.json'
desc_path.write_text(json.dumps(descriptions, indent=2, ensure_ascii=False), encoding='utf-8')

print(f'Exported {len(topics)} topics to {OUT_DIR}')
print(f'Topics: {[t.query_id for t in topics[:3]]} ...')
