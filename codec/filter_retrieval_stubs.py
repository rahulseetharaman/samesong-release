"""
Filter stub documents from dense retrieval results.

Some entries in the CODEC corpus (comets_documents.jsonl) are web scraping
artifacts — truncated Reuters wire stubs, Forbes author bios, etc. — with
only a title and no real article content. Dense retrieval (Contriever) ranks
these highly because their titles are strong semantic matches, but they
degrade downstream pipeline quality (RAG context, POSIX computation, etc.).

This script removes candidates whose segment text is shorter than a threshold,
modifying the retrieval JSON files in place and saving backups.

Usage:
    python codec/filter_retrieval_stubs.py \
      --retrieval_dir codec/retrieval/dense_big \
      --min_segment_len 500
"""
import json
import shutil
from argparse import ArgumentParser
from pathlib import Path

parser = ArgumentParser()
parser.add_argument('--retrieval_dir', type=str, required=True)
parser.add_argument('--min_segment_len', type=int, default=500,
                    help='Minimum segment character length to keep')
parser.add_argument('--backup_suffix', type=str, default='.bak',
                    help='Suffix for backup files (empty string to skip backup)')
args = parser.parse_args()

retrieval_dir = Path(args.retrieval_dir)
total_removed = 0
total_candidates = 0
files_modified = 0

for retrieval_file in sorted(retrieval_dir.glob('*.json')):
    data = json.loads(retrieval_file.read_text(encoding='utf-8'))
    modified = False

    for item in data:
        before = len(item['candidates'])
        item['candidates'] = [
            c for c in item['candidates']
            if len(c.get('doc', {}).get('segment', '')) >= args.min_segment_len
        ]
        removed = before - len(item['candidates'])
        total_removed += removed
        total_candidates += before
        if removed > 0:
            modified = True

    if modified:
        if args.backup_suffix:
            backup = retrieval_file.with_suffix(retrieval_file.suffix + args.backup_suffix)
            if not backup.exists():
                shutil.copy2(retrieval_file, backup)
        retrieval_file.write_text(
            json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')
        files_modified += 1

    kept = sum(len(item['candidates']) for item in data)
    topic = retrieval_file.stem
    print(f'{topic}: {kept} candidates kept')

print(f'\nRemoved {total_removed}/{total_candidates} stub candidates '
      f'(<{args.min_segment_len} chars) from {files_modified} files')
