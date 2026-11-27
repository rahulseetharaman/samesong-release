"""
Prepare ground truth documents for nugget creation on ClueWeb.

Uses TREC Web Track qrels (relevance >= 2) from ir_datasets to identify
relevant docs per topic, then looks up their text from a Pyserini index.

Output format matches single_create.py expectations:
  [{query: {qid, text}, candidates: [{docid, score, doc: {title, segment}}]}]

Covers TREC Web Track 2009 (topics 1-50) and 2012 (topics 151-200),
both evaluated over ClueWeb09.

Usage:
    python scripts/clueweb/prep_clueweb_nugget_docs.py --index /path/to/cw09b-index
    python scripts/clueweb/prep_clueweb_nugget_docs.py --index /path/to/cw09b-index --track cw09
    python scripts/clueweb/prep_clueweb_nugget_docs.py --index /path/to/cw09b-index --min_relevance 3

Prerequisites:
    - Pyserini Lucene index of ClueWeb09-B (or full ClueWeb09)
    - pip install ir_datasets pyserini
"""
import json
import os
from argparse import ArgumentParser
from pathlib import Path

import ir_datasets

os.environ.setdefault('OPENAI_API_KEY', 'placeholder')
from pyserini.search.lucene import LuceneSearcher

parser = ArgumentParser()
parser.add_argument('--index', type=str, required=True, help='Path to Pyserini/Lucene index of ClueWeb')
parser.add_argument('--output_dir', type=str, default='Query_variant_sensitivity/data/clueweb_nugget_docs')
parser.add_argument('--descriptions_dir', type=str, default='Query_variant_sensitivity/data/description')
parser.add_argument('--min_relevance', type=int, default=2, help='Minimum qrel relevance to include')
parser.add_argument('--track', type=str, default='all', choices=['cw09', 'cw12', 'all'],
                    help='Which TREC Web Track to process')
args = parser.parse_args()

OUTPUT_DIR = Path(args.output_dir)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

searcher = LuceneSearcher(str(args.index))

TRACKS = {
    'cw09': {
        'ir_dataset': 'clueweb09/en/trec-web-2009',
        'description_file': Path(args.descriptions_dir) / 'cw09.json',
        'prefix': 'cw09',
    },
    'cw12': {
        'ir_dataset': 'clueweb09/en/trec-web-2012',
        'description_file': Path(args.descriptions_dir) / 'cw12.json',
        'prefix': 'cw12',
    },
}

tracks_to_process = list(TRACKS.keys()) if args.track == 'all' else [args.track]

for track_name in tracks_to_process:
    track = TRACKS[track_name]
    prefix = track['prefix']
    track_output = OUTPUT_DIR / prefix
    track_output.mkdir(parents=True, exist_ok=True)

    descriptions = json.loads(track['description_file'].read_text(encoding='utf-8'))
    desc_by_number = {d['number']: d['description'] for d in descriptions}

    ds = ir_datasets.load(track['ir_dataset'])

    queries_by_id = {}
    try:
        for q in ds.queries_iter():
            queries_by_id[q.query_id] = q.query
    except Exception:
        pass

    relevant_docs: dict[str, list[tuple[str, int]]] = {}
    for qrel in ds.qrels_iter():
        if qrel.relevance >= args.min_relevance:
            relevant_docs.setdefault(qrel.query_id, []).append((qrel.doc_id, qrel.relevance))

    total_topics = 0
    total_docs = 0

    for qid in sorted(relevant_docs, key=lambda x: int(x)):
        topic_num = int(qid)
        query_text = queries_by_id.get(qid, desc_by_number.get(topic_num, ''))

        doc_pairs = relevant_docs[qid]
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
                    'segment': raw.get('contents', raw.get('body', '')),
                },
            })

        output = [{
            'query': {'qid': str(topic_num), 'text': query_text},
            'candidates': candidates,
        }]

        out_path = track_output / f'set_{topic_num}.json'
        out_path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding='utf-8')

        total_topics += 1
        total_docs += len(candidates)
        print(f'{prefix}/set_{topic_num}: {len(candidates)} relevant docs (rel >= {args.min_relevance})'
              f'{f", {missing} missing" if missing else ""}')

    print(f'\n{prefix}: {total_topics} topics, {total_docs} candidate docs total')

print(f'\nDone. Output in {OUTPUT_DIR}')
