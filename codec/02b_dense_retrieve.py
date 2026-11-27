"""
Dense retrieval over CODEC using a pre-built FAISS index.

Drop-in replacement for 02_retrieve.py (BM25). Reads the same query variant
files and writes output in the identical format so all downstream steps
(RAG generation, nugget assignment, pairsets, POSIX) work unchanged.

Usage:
    python codec/02b_dense_retrieve.py \
      --index_dir codec/dense_index \
      --queries_dir codec/queries/variants_big \
      --output_dir codec/retrieval/dense_big \
      --model facebook/contriever-msmarco \
      --top_k 5
"""
import json
from argparse import ArgumentParser
from pathlib import Path

import faiss
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

parser = ArgumentParser()
parser.add_argument('--index_dir', type=str, default='codec/dense_index')
parser.add_argument('--corpus', type=str, default='codec/comets_documents.jsonl')
parser.add_argument('--queries_dir', type=str, default='codec/queries/variants_big')
parser.add_argument('--output_dir', type=str, default='codec/retrieval/dense_big')
parser.add_argument('--model', type=str, default='facebook/contriever-msmarco')
parser.add_argument('--top_k', type=int, default=5)
parser.add_argument('--max_length', type=int, default=512)
parser.add_argument('--topic_id', type=str, default=None, help='Process single topic only')
parser.add_argument('--device', type=str, default=None)
args = parser.parse_args()

INDEX_DIR = Path(args.index_dir)
QUERIES_DIR = Path(args.queries_dir)
OUTPUT_DIR = Path(args.output_dir)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')

print('Loading FAISS index...')
index = faiss.read_index(str(INDEX_DIR / 'index.faiss'))
docids = json.loads((INDEX_DIR / 'docids.json').read_text(encoding='utf-8'))
print(f'Index: {index.ntotal} vectors')

print('Loading corpus for doc text lookup...')
corpus = {}
with open(args.corpus, encoding='utf-8') as f:
    for line in f:
        doc = json.loads(line)
        corpus[doc['id']] = doc
print(f'Corpus: {len(corpus)} documents')

print('Loading encoder...')
tokenizer = AutoTokenizer.from_pretrained(args.model)
model = AutoModel.from_pretrained(args.model).to(device).eval()


def mean_pool(outputs, attention_mask):
    hidden = outputs.last_hidden_state
    mask_expanded = attention_mask.unsqueeze(-1).expand(hidden.size()).float()
    return (hidden * mask_expanded).sum(1) / mask_expanded.sum(1).clamp(min=1e-9)


def encode_queries(queries: list[str]) -> np.ndarray:
    inputs = tokenizer(
        queries, padding=True, truncation=True,
        max_length=args.max_length, return_tensors='pt',
    ).to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    embs = mean_pool(outputs, inputs['attention_mask'])
    embs = torch.nn.functional.normalize(embs, p=2, dim=1)
    return embs.cpu().numpy().astype(np.float32)


def retrieve(query_emb: np.ndarray, top_k: int) -> list[dict]:
    scores, indices = index.search(query_emb.reshape(1, -1), top_k)
    candidates = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue
        did = docids[idx]
        doc = corpus.get(did, {})
        candidates.append({
            'docid': did,
            'score': float(score),
            'doc': {
                'title': doc.get('title', ''),
                'segment': doc.get('contents', ''),
            },
        })
    return candidates


def process_topic(topic_id: str) -> None:
    variants_file = QUERIES_DIR / f'{topic_id}.json'
    if not variants_file.exists():
        print(f'No variants file for {topic_id}, skipping')
        return

    out_path = OUTPUT_DIR / f'{topic_id}.json'
    if out_path.exists():
        print(f'Skipping {topic_id}: already done')
        return

    variants = json.loads(variants_file.read_text(encoding='utf-8'))
    if isinstance(variants, dict):
        queries = variants['queries']
    elif isinstance(variants[0], str):
        queries = variants
    else:
        queries = [v['query'] for v in variants]

    query_embs = encode_queries(queries)
    results = []
    for i, q in enumerate(queries):
        candidates = retrieve(query_embs[i], args.top_k)
        results.append({'query': {'qid': topic_id, 'text': q}, 'candidates': candidates})

    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'{topic_id}: retrieved top-{args.top_k} for {len(queries)} variants')


if args.topic_id:
    process_topic(args.topic_id)
else:
    for f in sorted(QUERIES_DIR.glob('*.json')):
        process_topic(f.stem)
