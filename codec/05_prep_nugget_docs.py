"""
Prepare ground truth documents for nugget creation.
Uses CODEC qrels (relevance >= 2) to identify relevant docs per topic,
then looks up their text from the Pyserini index.

Output format matches 02_retrieve.py so single_create.py can consume it directly:
  [{query: {qid, text}, candidates: [{docid, score, doc: {title, segment}}]}]

Each topic gets ONE entry (not per-query-variant) since nuggets are topic-level.

Usage:
    python codec/05_prep_nugget_docs.py
    python codec/05_prep_nugget_docs.py --min_relevance 3  # stricter filter
    python codec/05_prep_nugget_docs.py --topic_id economics-1
"""
import json
import os
from argparse import ArgumentParser
from pathlib import Path

import ir_datasets

os.environ.setdefault('OPENAI_API_KEY', 'placeholder')
from pyserini.search.lucene import LuceneSearcher

parser = ArgumentParser()
parser.add_argument('--index', type=str, default='codec/index')
parser.add_argument('--output_dir', type=str, default='codec/nugget_docs')
parser.add_argument('--min_relevance', type=int, default=2, help='Minimum qrel relevance to include')
parser.add_argument('--topic_id', type=str, default=None, help='Process single topic only')
args = parser.parse_args()

OUTPUT_DIR = Path(args.output_dir)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ds = ir_datasets.load('codec')
searcher = LuceneSearcher(str(args.index))

queries_by_id = {t.query_id: t.query for t in ds.queries_iter()}

relevant_docs: dict[str, list[tuple[str, int]]] = {}
for qrel in ds.qrels_iter():
    if qrel.relevance >= args.min_relevance:
        relevant_docs.setdefault(qrel.query_id, []).append((qrel.doc_id, qrel.relevance))

for topic_id in sorted(relevant_docs):
    if args.topic_id and topic_id != args.topic_id:
        continue

    doc_pairs = relevant_docs[topic_id]
    doc_pairs.sort(key=lambda x: x[1], reverse=True)

    candidates = []
    missing = 0
    for docid, relevance in doc_pairs:
        doc = searcher.doc(docid)
        if doc is None:
            missing += 1
            continue
        raw = json.loads(doc.raw())
        candidates.append({
            'docid': docid,
            'score': float(relevance),
            'doc': {
                'title': raw.get('title', ''),
                'segment': raw.get('contents', ''),
            },
        })

    query_text = queries_by_id.get(topic_id, '')
    output = [{
        'query': {'qid': topic_id, 'text': query_text},
        'candidates': candidates,
    }]

    out_path = OUTPUT_DIR / f'{topic_id}.json'
    out_path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding='utf-8')
    found = len(candidates)
    print(f'{topic_id}: {found} relevant docs (rel >= {args.min_relevance}){f", {missing} missing from index" if missing else ""}')

print(f'\nWrote {len(relevant_docs) if not args.topic_id else 1} topic files to {OUTPUT_DIR}')
