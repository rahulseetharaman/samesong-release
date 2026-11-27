"""
Rebuild the paper's tables from the per-topic CSVs in results/.

  Table 1  Nugget recall + pairwise Borda win rate (CODEC, GPT-4o family, BM25)
  Table 3  Pairwise Borda win rate, Qwen3 family (BM25)
  Table 4  Nugget recall, soft/strict x all/vital, every configuration
  Fig. 1   Mean POSIX per paradigm and configuration (Gemma scorer)
  Table 6  Pairwise Borda win rate on TREC Web Track 2009 / 2012
  Rebuttal Pairwise with the Prometheus-2 judge; POSIX with the Llama-3.1-8B scorer

Nugget recall: per query variant, recall = (#support + 0.5 * #partial) / #nuggets
(soft) or #support / #nuggets (strict); averaged over the variants of a topic,
then over topics.

Borda win rate: every head-to-head comparison is pooled across topics; a win
scores 1, a tie 0.5 (micro average, as in the paper).

Usage:
  python make_paper_tables.py               # reads results/
  python make_paper_tables.py --results_dir results --markdown > tables.md
"""

import csv
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from statistics import mean

parser = ArgumentParser()
parser.add_argument('--results_dir', type=str, default='results')
args = parser.parse_args()
RES = Path(args.results_dir)

PARADIGMS = ['gen', 'rag', 'ret']
HEAD = ['GEN', 'RAG', 'RET']

# (label, gen/rag config, ret config)
GPT_ROWS = [
    ('4o-mini x 4o-mini', 'mini_mini', 'mini'),
    ('4o-mini x 4o',      'mini_big',  'mini'),
    ('4o x 4o-mini',      'big_mini',  'big'),
    ('4o x 4o',           'big_big',   'big'),
]
QWEN_ROWS = [
    ('Q3-8B x Q3-8B',   'qwen_nothink_mini_mini', 'qwen_nothink_mini'),
    ('Q3-8B x Q3-32B',  'qwen_nothink_mini_big',  'qwen_nothink_mini'),
    ('Q3-32B x Q3-8B',  'qwen_nothink_big_mini',  'qwen_nothink_big'),
    ('Q3-32B x Q3-32B', 'qwen_nothink_big_big',   'qwen_nothink_big'),
]
DENSE_ROWS = [(lbl, f'dense_{g}', f'dense_{r}') for lbl, g, r in GPT_ROWS]


def read(name):
    path = RES / name
    if not path.exists():
        return []
    with path.open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


def fmt(v, nd=3):
    return '  -  ' if v is None else f'{v:.{nd}f}'


def table(title, header, rows):
    print(f'\n### {title}\n')
    print('| ' + ' | '.join(header) + ' |')
    print('|' + '---|' * len(header))
    for r in rows:
        print('| ' + ' | '.join(r) + ' |')


# ------------------------------------------------------------------ nugget recall
RECALL = defaultdict(lambda: defaultdict(list))   # (paradigm, config) -> topic -> [row]
for r in read('codec_nugget_recall.csv'):
    RECALL[(r['paradigm'], r['config'])][r['topic']].append(r)


def recall(paradigm, config, scope='all', strict=False):
    topics = RECALL.get((paradigm, config))
    if not topics:
        return None
    per_topic = []
    for recs in topics.values():
        vals = []
        for r in recs:
            n = int(r[f'n_{scope}'])
            if n == 0:
                continue
            credit = int(r[f'support_{scope}']) + (0 if strict else 0.5 * int(r[f'partial_{scope}']))
            vals.append(credit / n)
        if vals:
            per_topic.append(mean(vals))
    return mean(per_topic) if per_topic else None


# ------------------------------------------------------------------ pairwise
PAIRS = defaultdict(list)   # (dataset, judge, config) -> [row]
for r in read('pairwise_judgments.csv'):
    PAIRS[(r['dataset'], r['judge'], r['config'])].append(r)


def borda(dataset, judge, config):
    comps = PAIRS.get((dataset, judge, config))
    if not comps:
        return {p: None for p in PARADIGMS}, 0
    wins, total = defaultdict(float), defaultdict(int)
    for c in comps:
        a, b, w = c['paradigm_a'], c['paradigm_b'], c['winner']
        wins[a] += 1.0 if w == 'A' else (0.5 if w == 'T' else 0.0)
        wins[b] += 1.0 if w == 'B' else (0.5 if w == 'T' else 0.0)
        total[a] += 1
        total[b] += 1
    n_topics = len({c['topic'] for c in comps})
    return {p: (wins[p] / total[p] if total[p] else None) for p in PARADIGMS}, n_topics


# ------------------------------------------------------------------ POSIX
POSIX = defaultdict(list)   # (scorer, paradigm, config) -> [posix]
for r in read('posix.csv'):
    POSIX[(r['scorer'], r['paradigm'], r['config'])].append(float(r['posix']))


def posix(scorer, paradigm, config):
    vals = POSIX.get((scorer, paradigm, config))
    return (mean(vals), len(vals)) if vals else (None, 0)


# ================================================================== tables
def table1():
    rows = []
    for lbl, cfg, ret in GPT_ROWS:
        rows.append([lbl, 'Nugget'] + [fmt(recall(p, ret if p == 'ret' else cfg)) for p in PARADIGMS])
        b, _ = borda('codec', 'glm', cfg)
        rows.append([lbl, 'Pairwise'] + [fmt(b[p]) for p in PARADIGMS])
    table('Table 1 - CODEC utility, GPT-4o family, BM25', ['QV x Ans', 'Measure'] + HEAD, rows)


def table3():
    rows = []
    for fam, spec in (('GPT-4o', GPT_ROWS), ('Qwen3', QWEN_ROWS)):
        for lbl, cfg, _ in spec:
            b, n = borda('codec', 'glm', cfg)
            rows.append([fam, lbl, str(n)] + [fmt(b[p]) for p in PARADIGMS])
    table('Tables 2/3 - CODEC pairwise Borda win rate, BM25 (GLM judge)',
          ['Family', 'QV x Ans', 'Topics'] + HEAD, rows)


def table4():
    rows = []
    blocks = (('GPT-4o, BM25', GPT_ROWS, PARADIGMS),
              ('GPT-4o, Contriever', DENSE_ROWS, ['rag', 'ret']),
              ('Qwen3 non-thinking, BM25', QWEN_ROWS, PARADIGMS))
    for block, spec, paradigms in blocks:
        for lbl, cfg, ret in spec:
            for p in paradigms:
                c = ret if p == 'ret' else cfg
                rows.append([block, lbl, p.upper()] + [
                    fmt(recall(p, c, 'all')), fmt(recall(p, c, 'vital')),
                    fmt(recall(p, c, 'all', strict=True)), fmt(recall(p, c, 'vital', strict=True))])
    table('Table 4 - CODEC nugget recall (GLM-4 judge)',
          ['Block', 'QV x Ans', 'Paradigm', 'Soft all', 'Soft vital', 'Strict all', 'Strict vital'], rows)


def fig1(scorer, title):
    rows = []
    spec = [(f'GPT-4o: {l}', c, r) for l, c, r in GPT_ROWS]
    if scorer == 'gemma-3-1b-it':
        # Figure 1 plots the Qwen3 configs prefixed `qwen_` (see README, "Known discrepancies").
        spec += [(f'Qwen3: {l}', c.replace('qwen_nothink_', 'qwen_'), r.replace('qwen_nothink_', 'qwen_'))
                 for l, c, r in QWEN_ROWS]
    for lbl, cfg, ret in spec:
        vals = [posix(scorer, p, ret if p == 'ret' else cfg) for p in PARADIGMS]
        rows.append([lbl] + [f'{fmt(m, 2)} (n={n})' for m, n in vals])
    table(title, ['Config'] + HEAD, rows)


def prometheus():
    rows = []
    for lbl, cfg, _ in GPT_ROWS:
        b, n = borda('codec', 'prometheus2', cfg)
        rows.append([lbl, str(n)] + [fmt(b[p], 2) for p in PARADIGMS])
    table('Rebuttal - CODEC pairwise Borda win rate, Prometheus-2 judge', ['QV x Ans', 'Topics'] + HEAD, rows)


def table6():
    rows = []
    for track, prefix in (('TREC 2009', 'cw09'), ('TREC 2012', 'cw12')):
        for lbl, cfg, _ in GPT_ROWS:
            b, n = borda('trec_web', 'gpt-4o', f'{prefix}_{cfg}')
            rows.append([track, lbl, str(n)] + [fmt(b[p]) for p in PARADIGMS])
    table('Table 6 - TREC Web Track pairwise Borda win rate', ['Track', 'QV x Ans', 'Topics'] + HEAD, rows)


if __name__ == '__main__':
    print('# The Same Song Sung Differently - tables rebuilt from results/')
    table1()
    table3()
    table4()
    fig1('gemma-3-1b-it', 'Figure 1 - mean POSIX sensitivity (scorer: gemma-3-1b-it)')
    table6()
    prometheus()
    fig1('llama-3.1-8b-instruct', 'Rebuttal - mean POSIX sensitivity (scorer: Llama-3.1-8B-Instruct)')
