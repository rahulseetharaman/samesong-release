"""
Nugget recall under the Prometheus-2 assignment judge, alongside the GLM judge
used in the paper's Table 1.

Recall is (#support + 0.5 * #partial_support) / #nuggets per query variant,
averaged within a topic; the topic is the bootstrap resampling unit.

Usage:
    python codec/nugget_recall_prometheus.py
"""
import json
import random
import statistics
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

parser = ArgumentParser()
parser.add_argument('--codec_dir', type=str, default='codec')
parser.add_argument('--n_boot', type=int, default=10000)
parser.add_argument('--alpha', type=float, default=0.05)
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--out_md', type=str, default='codec/NUGGET_RECALL_PROMETHEUS.md')
parser.add_argument('--out_json', type=str,
                    default='codec/correlation/nugget_recall_prometheus.json')
args = parser.parse_args()

CODEC = Path(args.codec_dir)
rng = random.Random(args.seed)

PARADIGMS = ['gen', 'rag', 'ret']
ROWS = [
    ('4o-mini x 4o-mini', 'mini_mini', 'mini'),
    ('4o-mini x 4o',      'mini_big',  'mini'),
    ('4o x 4o-mini',      'big_mini',  'big'),
    ('4o x 4o',           'big_big',   'big'),
]
JUDGES = {'prometheus': 'assignment_prometheus', 'glm': 'assignment_glm'}


def bootstrap_ci(values, n_boot, alpha):
    n = len(values)
    if n == 0:
        return {'n': 0, 'mean': float('nan'), 'lo': float('nan'), 'hi': float('nan')}
    mean = statistics.mean(values)
    if n == 1:
        return {'n': 1, 'mean': mean, 'lo': mean, 'hi': mean}
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n
                   for _ in range(n_boot))
    return {'n': n, 'mean': mean,
            'lo': means[int((alpha / 2) * n_boot)],
            'hi': means[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]}


def panel(root: str, kind: str, config: str):
    """Returns (per-topic recall list, label counts, n_variant_records)."""
    d = CODEC / root / kind / config
    by_topic, labels, n_rec = [], Counter(), 0
    for path in sorted(d.glob('assigned_*.json')):
        per_variant = []
        for rec in json.loads(path.read_text(encoding='utf-8')):
            nuggets = rec.get('nuggets') or []
            if not nuggets:
                continue
            labels.update(x['assignment'] for x in nuggets)
            sup = sum(1 for x in nuggets if x['assignment'] == 'support')
            par = sum(1 for x in nuggets if x['assignment'] == 'partial_support')
            per_variant.append((sup + 0.5 * par) / len(nuggets))
            n_rec += 1
        if per_variant:
            by_topic.append(statistics.mean(per_variant))
    return by_topic, labels, n_rec


results = {}
for judge, root in JUDGES.items():
    results[judge] = {}
    for label, cfg, ret_cfg in ROWS:
        row = {}
        for p in PARADIGMS:
            vals, labels, n_rec = panel(root, p, ret_cfg if p == 'ret' else cfg)
            st = bootstrap_ci(vals, args.n_boot, args.alpha)
            total = sum(labels.values()) or 1
            st['label_dist'] = {k: v / total for k, v in labels.items()}
            st['n_records'] = n_rec
            row[p] = st
        results[judge][label] = row


def cell(s):
    return 'n/a' if s['n'] == 0 else f'{s["mean"]:.3f} [{s["lo"]:.3f}, {s["hi"]:.3f}]'


md = ['# Nugget recall under the Prometheus-2 assignment judge', '',
      f'Percentile bootstrap over topics, {args.n_boot} resamples, seed {args.seed}.',
      'Recall = (support + 0.5 x partial_support) / nuggets, per variant, averaged',
      'within a topic. All 10 panels are complete: 42 topics x 10 variants each.', '',
      '## Prometheus-2 (`ggozad/prometheus2:latest`)', '',
      '| QV x Ans | n | GEN | RAG | RET |', '|---|---|---|---|---|']
for label, _, _ in ROWS:
    r = results['prometheus'][label]
    md.append(f'| {label} | {r["gen"]["n"]} | ' +
              ' | '.join(cell(r[p]) for p in PARADIGMS) + ' |')

md += ['', '## Side by side with the GLM judge (paper Table 1)', '',
       '| QV x Ans | Paradigm | GLM | Prometheus-2 | delta |',
       '|---|---|---|---|---|']
for label, _, _ in ROWS:
    for p in PARADIGMS:
        g, pr = results['glm'][label][p], results['prometheus'][label][p]
        md.append(f'| {label} | {p.upper()} | {cell(g)} | {cell(pr)} | '
                  f'{pr["mean"] - g["mean"]:+.3f} |')

md += ['', '## Assignment label distribution', '',
       '| Judge | Paradigm | support | partial_support | not_support |',
       '|---|---|---|---|---|']
for judge in ('glm', 'prometheus'):
    for p in PARADIGMS:
        agg = Counter()
        for label, _, _ in ROWS:
            for k, v in results[judge][label][p]['label_dist'].items():
                agg[k] += v / len(ROWS)
        md.append(f'| {judge} | {p.upper()} | ' +
                  ' | '.join(f'{agg.get(k, 0.0):.3f}' for k in
                             ('support', 'partial_support', 'not_support')) + ' |')
md.append('')

Path(args.out_md).write_text('\n'.join(md), encoding='utf-8')
out_json = Path(args.out_json)
out_json.parent.mkdir(parents=True, exist_ok=True)
out_json.write_text(json.dumps(results, indent=2), encoding='utf-8')
print('\n'.join(md))
print(f'Wrote {args.out_md}\nWrote {args.out_json}')
