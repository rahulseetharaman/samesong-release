"""
BM25 retrieval over CODEC index for all query variants.
Input:  queries/<topic_id>/variants.json  (output of gen_query.py adapted for CODEC)
Output: retrieval/<topic_id>.json  — list of {query, candidates:[{docid, score, doc}]}
"""
import json
import os
import sys
from argparse import ArgumentParser
from pathlib import Path

# Pyserini imports OpenAiDocumentEncoder at module level and instantiates an
# openai.OpenAI() client unconditionally — set a placeholder so BM25 works
# without an OpenAI key.
os.environ.setdefault('OPENAI_API_KEY', 'placeholder')

from pyserini.search.lucene import LuceneSearcher

parser = ArgumentParser()
parser.add_argument('--index', type=str, default='codec/index')
parser.add_argument('--queries_dir', type=str, default='codec/queries/variants')
parser.add_argument('--output_dir', type=str, default='codec/retrieval')
parser.add_argument('--top_k', type=int, default=5)
parser.add_argument('--topic_id', type=str, default=None, help='Process single topic only')
args = parser.parse_args()

INDEX = Path(args.index)
QUERIES_DIR = Path(args.queries_dir)
OUTPUT_DIR = Path(args.output_dir)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

searcher = LuceneSearcher(str(INDEX))
searcher.set_bm25(k1=0.9, b=0.4)


def retrieve(query_text: str, top_k: int) -> list[dict]:
    hits = searcher.search(query_text, k=top_k)
    candidates = []
    for hit in hits:
        doc = searcher.doc(hit.docid)
        raw = json.loads(doc.raw())
        candidates.append({
            'docid': hit.docid,
            'score': hit.score,
            'doc': {
                'title': raw.get('title', ''),
                'segment': raw.get('contents', ''),
            },
        })
    return candidates


def process_topic(topic_id: str) -> None:
    variants_file = QUERIES_DIR / f'{topic_id}.json'
    if not variants_file.exists():
        print(f'No variants file for {topic_id}, skipping')
        return

    variants = json.loads(variants_file.read_text(encoding='utf-8'))
    if isinstance(variants, dict):
        queries = variants['queries']
    elif isinstance(variants[0], str):
        queries = variants
    else:
        queries = [v['query'] for v in variants]

    results = []
    for q in queries:
        candidates = retrieve(q, args.top_k)
        results.append({'query': {'qid': topic_id, 'text': q}, 'candidates': candidates})

    out_path = OUTPUT_DIR / f'{topic_id}.json'
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'{topic_id}: retrieved top-{args.top_k} for {len(queries)} variants')


if args.topic_id:
    process_topic(args.topic_id)
else:
    for f in sorted(QUERIES_DIR.glob('*.json')):
        process_topic(f.stem)
