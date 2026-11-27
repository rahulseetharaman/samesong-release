"""
Build a FAISS index over the CODEC corpus using a dense encoder.

Encodes all documents from comets_documents.jsonl, builds a flat inner-product
FAISS index, and saves it alongside a docid mapping.

Usage:
    python codec/02a_dense_index.py \
      --corpus codec/comets_documents.jsonl \
      --output_dir codec/dense_index \
      --model facebook/contriever-msmarco \
      --batch_size 256
"""
import json
import struct
from argparse import ArgumentParser
from pathlib import Path

import faiss
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

parser = ArgumentParser()
parser.add_argument('--corpus', type=str, default='codec/comets_documents.jsonl')
parser.add_argument('--output_dir', type=str, default='codec/dense_index')
parser.add_argument('--model', type=str, default='facebook/contriever-msmarco')
parser.add_argument('--batch_size', type=int, default=256)
parser.add_argument('--max_length', type=int, default=512)
parser.add_argument('--device', type=str, default=None, help='e.g. cuda:0 (auto-detect if omitted)')
args = parser.parse_args()

OUTPUT_DIR = Path(args.output_dir)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')

tokenizer = AutoTokenizer.from_pretrained(args.model)
model = AutoModel.from_pretrained(args.model).to(device).eval()


def mean_pool(outputs, attention_mask):
    hidden = outputs.last_hidden_state
    mask_expanded = attention_mask.unsqueeze(-1).expand(hidden.size()).float()
    return (hidden * mask_expanded).sum(1) / mask_expanded.sum(1).clamp(min=1e-9)


def encode_batch(texts: list[str]) -> np.ndarray:
    inputs = tokenizer(
        texts, padding=True, truncation=True,
        max_length=args.max_length, return_tensors='pt',
    ).to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    embs = mean_pool(outputs, inputs['attention_mask'])
    embs = torch.nn.functional.normalize(embs, p=2, dim=1)
    return embs.cpu().numpy().astype(np.float32)


print('Loading corpus...')
docs = []
with open(args.corpus, encoding='utf-8') as f:
    for line in f:
        doc = json.loads(line)
        docs.append(doc)

print(f'Loaded {len(docs)} documents')

docids = [d['id'] for d in docs]
dim = None
all_embeddings = []

for i in range(0, len(docs), args.batch_size):
    batch = docs[i:i + args.batch_size]
    texts = [f"{d.get('title', '')} {d.get('contents', '')}" for d in batch]
    embs = encode_batch(texts)
    if dim is None:
        dim = embs.shape[1]
    all_embeddings.append(embs)
    if (i // args.batch_size) % 50 == 0:
        print(f'  Encoded {i + len(batch)}/{len(docs)} documents')

print('Building FAISS index...')
embeddings = np.vstack(all_embeddings)
index = faiss.IndexFlatIP(dim)
index.add(embeddings)
print(f'Index built: {index.ntotal} vectors, dim={dim}')

faiss.write_index(index, str(OUTPUT_DIR / 'index.faiss'))
(OUTPUT_DIR / 'docids.json').write_text(json.dumps(docids), encoding='utf-8')

print(f'Saved index to {OUTPUT_DIR}')
