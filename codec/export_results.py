"""
Condense the raw CODEC pipeline outputs into small per-topic CSVs under results/.

The raw outputs (nugget assignments, POSIX pairsets) are several GB; the CSVs
written here are what `make_paper_tables.py` reads to rebuild the paper tables.

Inputs (relative to --codec_dir, default `codec`):
  assignment_glm/{gen,rag,ret}/<config>/assigned_<topic>.json   nugget support labels
  nuggets/nuggets.json                                          gold nuggets (vital/okay labels)
  pairwise_nuggetized/<config>/<topic>.json                     GLM pairwise judgments
  pairwise_nuggetized_prometheus/<config>/<topic>.json          Prometheus-2 pairwise judgments
  pairwise_clueweb/<config>/set_<n>.json                        TREC Web pairwise judgments
  posix/out/{gen,rag,ret}/<config>/pairset_<idx>.json           per-topic POSIX

Outputs:
  results/codec_nugget_recall.csv   one row per (paradigm, config, topic, query variant)
  results/pairwise_judgments.csv    one row per pairwise comparison
  results/posix.csv                 one row per (scorer, paradigm, config, topic)

Usage:
  python codec/export_results.py --codec_dir codec --out_dir results
"""

import csv
import json
from argparse import ArgumentParser
from pathlib import Path

parser = ArgumentParser()
parser.add_argument('--codec_dir', type=str, default='codec')
parser.add_argument('--out_dir', type=str, default='results')
parser.add_argument('--importance_nuggets', type=str, default=None,
                    help='Gold-nugget file providing vital/okay labels '
                         '(default: <codec_dir>/nuggets/nuggets.json)')
args = parser.parse_args()

CODEC = Path(args.codec_dir)
OUT = Path(args.out_dir)
OUT.mkdir(parents=True, exist_ok=True)

# Topic order used when the POSIX pairsets were built (pairset_<idx> -> topic).
TOPIC_IDS = sorted(p.stem for p in (CODEC / 'queries').glob('*.tsv'))


def importance_lookup() -> dict:
    path = Path(args.importance_nuggets) if args.importance_nuggets else CODEC / 'nuggets' / 'nuggets.json'
    lookup = {}
    for topic in json.loads(path.read_text(encoding='utf-8')):
        for n in topic['nuggets']:
            lookup[(topic['qid'], n['text'])] = n.get('importance', 'okay')
    return lookup


def export_nugget_recall():
    imp = importance_lookup()
    rows = []
    base = CODEC / 'assignment_glm'
    for paradigm_dir in sorted(p for p in base.iterdir() if p.is_dir()):
        for cfg_dir in sorted(p for p in paradigm_dir.iterdir() if p.is_dir()):
            for path in sorted(cfg_dir.glob('assigned_*.json')):
                topic = path.stem.replace('assigned_', '')
                for v_idx, rec in enumerate(json.loads(path.read_text(encoding='utf-8'))):
                    nuggets = rec.get('nuggets') or []
                    if not nuggets:
                        continue
                    row = {'paradigm': paradigm_dir.name, 'config': cfg_dir.name, 'topic': topic,
                           'variant': v_idx, 'query': rec.get('query', '')}
                    for scope in ('all', 'vital'):
                        sub = [n for n in nuggets
                               if scope == 'all' or (n.get('importance') or imp.get((topic, n['text']), 'okay')) == 'vital']
                        row[f'n_{scope}'] = len(sub)
                        row[f'support_{scope}'] = sum(n['assignment'] == 'support' for n in sub)
                        row[f'partial_{scope}'] = sum(n['assignment'] == 'partial_support' for n in sub)
                    rows.append(row)
    write(OUT / 'codec_nugget_recall.csv', rows)


def export_pairwise():
    rows = []
    sources = [('codec', 'glm', CODEC / 'pairwise_nuggetized'),
               ('codec', 'prometheus2', CODEC / 'pairwise_nuggetized_prometheus'),
               ('trec_web', 'gpt-4o', CODEC / 'pairwise_clueweb')]
    for dataset, judge, base in sources:
        if not base.exists():
            continue
        for cfg_dir in sorted(p for p in base.iterdir() if p.is_dir()):
            for path in sorted(cfg_dir.glob('*.json')):
                if path.name == 'summary.json':
                    continue
                data = json.loads(path.read_text(encoding='utf-8'))
                topic = str(data.get('topic_id', path.stem))
                for c in data.get('comparisons', []):
                    rows.append({'dataset': dataset, 'judge': judge,
                                 'judge_model': data.get('judge_model', ''),
                                 'config': cfg_dir.name, 'topic': topic,
                                 'query': c.get('query', ''),
                                 'paradigm_a': c['paradigm_a'], 'paradigm_b': c['paradigm_b'],
                                 'winner': c['winner']})
    write(OUT / 'pairwise_judgments.csv', rows)


def export_posix():
    rows = []
    base = CODEC / 'posix' / 'out'
    for paradigm in ('gen', 'rag', 'ret'):
        pdir = base / paradigm
        if not pdir.exists():
            continue
        for cfg_dir in sorted(p for p in pdir.iterdir() if p.is_dir()):
            name = cfg_dir.name
            scorer = 'gemma-3-1b-it'
            for suffix, label in (('_llama8b', 'llama-3.1-8b-instruct'),):
                if name.endswith(suffix):
                    name, scorer = name[:-len(suffix)], label
            for path in sorted(cfg_dir.glob('pairset_*.json')):
                idx = int(path.stem.split('_')[1])
                d = json.loads(path.read_text(encoding='utf-8'))
                rows.append({'scorer': scorer, 'paradigm': paradigm, 'config': name,
                             'topic': TOPIC_IDS[idx] if idx < len(TOPIC_IDS) else f'unknown_{idx}',
                             'posix': d['sen'], 'avg_cosine': d.get('avg_cosine')})
    write(OUT / 'posix.csv', rows)


def write(path: Path, rows: list[dict]):
    if not rows:
        print(f'[skip] {path} (no input found)')
        return
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f'[ok] {path}: {len(rows)} rows')


if __name__ == '__main__':
    export_nugget_recall()
    export_pairwise()
    export_posix()
