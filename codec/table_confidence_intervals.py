"""
95% confidence intervals for Tables 1-3 of the Same Song paper.

Both reported measures are means over topics, so the topic is the resampling
unit: query variants within a topic share a gold-nugget set and an information
need and are not independent. Per-topic values are formed first (collapsing
variants), then a percentile bootstrap over topics gives the interval.

  Nugget recall = (#support + 0.5 * #partial_support) / #nuggets, per variant,
                  averaged within a topic.   [reproduces the paper's Table 1]
  Borda win rate = (wins + 0.5*ties) / comparisons for that paradigm in a topic.

Sources:
  nugget recall -> codec/assignment_glm/{kind}/{config}/assigned_*.json
  Borda         -> codec/pairwise_nuggetized/{config}/{topic}.json  (GLM judge)

Usage:
    python codec/table_confidence_intervals.py
"""
import json
import random
import statistics
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

parser = ArgumentParser()
parser.add_argument('--codec_dir', type=str, default='codec')
parser.add_argument('--n_boot', type=int, default=10000)
parser.add_argument('--alpha', type=float, default=0.05)
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--out_md', type=str, default='codec/TABLE_CONFIDENCE_INTERVALS.md')
parser.add_argument('--out_json', type=str, default='codec/correlation/table_confidence_intervals.json')
args = parser.parse_args()

CODEC = Path(args.codec_dir)
rng = random.Random(args.seed)

PARADIGMS = ['gen', 'rag', 'ret']
LABEL = {'gen': 'Generation', 'rag': 'RAG', 'ret': 'Retrieval'}

# Table rows -> (config for gen/rag, config for ret).  Retrieval depends only on
# the query-variant generator, so big_big and big_mini share ret/big.
GPT_ROWS = [
    ('4o-mini x 4o-mini', 'mini_mini', 'mini'),
    ('4o-mini x 4o',      'mini_big',  'mini'),
    ('4o x 4o-mini',      'big_mini',  'big'),
    ('4o x 4o',           'big_big',   'big'),
]
QWEN_ROWS = [
    ('Q3-8B x Q3-8B',   'qwen_nothink_mini_mini', None),
    ('Q3-8B x Q3-32B',  'qwen_nothink_mini_big',  None),
    ('Q3-32B x Q3-8B',  'qwen_nothink_big_mini',  None),
    ('Q3-32B x Q3-32B', 'qwen_nothink_big_big',   None),
]


def bootstrap_ci(values: list[float], n_boot: int, alpha: float) -> dict:
    """Percentile bootstrap over the topic-level values."""
    n = len(values)
    if n == 0:
        return {'n': 0, 'mean': float('nan'), 'lo': float('nan'),
                'hi': float('nan'), 'se': float('nan')}
    mean = statistics.mean(values)
    if n == 1:
        return {'n': 1, 'mean': mean, 'lo': mean, 'hi': mean, 'se': 0.0}
    means = []
    for _ in range(n_boot):
        means.append(sum(values[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    lo = means[int((alpha / 2) * n_boot)]
    hi = means[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    return {'n': n, 'mean': mean, 'lo': lo, 'hi': hi,
            'se': statistics.stdev(values) / (n ** 0.5)}


# ---------------------------------------------------------------- nugget recall
def nugget_recall_by_topic(kind: str, config: str) -> dict[str, float]:
    """topic -> mean recall over that topic's query variants."""
    d = CODEC / 'assignment_glm' / kind / config
    out = {}
    for path in sorted(d.glob('assigned_*.json')):
        per_variant = []
        for rec in json.loads(path.read_text(encoding='utf-8')):
            nuggets = rec.get('nuggets') or []
            if not nuggets:
                continue
            sup = sum(1 for x in nuggets if x['assignment'] == 'support')
            par = sum(1 for x in nuggets if x['assignment'] == 'partial_support')
            per_variant.append((sup + 0.5 * par) / len(nuggets))
        if per_variant:
            out[path.stem.replace('assigned_', '')] = statistics.mean(per_variant)
    return out


# ------------------------------------------------------------------ borda rates
def borda_by_topic(config: str) -> dict[str, dict[str, float]]:
    """topic -> {paradigm: win rate within that topic}."""
    d = CODEC / 'pairwise_nuggetized' / config
    out = {}
    for path in sorted(d.glob('*.json')):
        if path.name == 'summary.json':
            continue
        data = json.loads(path.read_text(encoding='utf-8'))
        comps = data.get('comparisons', [])
        if not comps:
            continue
        wins = defaultdict(float)
        total = defaultdict(int)
        for c in comps:
            pa, pb, w = c['paradigm_a'], c['paradigm_b'], c['winner']
            wins[pa] += 1.0 if w == 'A' else (0.5 if w == 'T' else 0.0)
            wins[pb] += 1.0 if w == 'B' else (0.5 if w == 'T' else 0.0)
            total[pa] += 1
            total[pb] += 1
        out[data.get('topic_id', path.stem)] = {
            'rates': {p: wins[p] / total[p] for p in PARADIGMS if total[p]},
            'wins': dict(wins),
            'total': dict(total),
        }
    return out


def row_stats(measure: str, gen_cfg: str, ret_cfg: str | None) -> dict:
    res = {}
    if measure == 'nugget':
        for p in PARADIGMS:
            kind = p
            cfg = ret_cfg if p == 'ret' else gen_cfg
            if cfg is None:
                continue
            res[p] = bootstrap_ci(list(nugget_recall_by_topic(kind, cfg).values()),
                                  args.n_boot, args.alpha)
    else:
        by_topic = borda_by_topic(gen_cfg)
        for p in PARADIGMS:
            st = bootstrap_ci([v['rates'][p] for v in by_topic.values() if p in v['rates']],
                              args.n_boot, args.alpha)
            # The paper pools all head-to-head comparisons (micro average); a topic
            # with a missing comparison then carries less weight than in the
            # topic-level mean. Report the published micro estimate as the point.
            w = sum(v['wins'].get(p, 0.0) for v in by_topic.values())
            t = sum(v['total'].get(p, 0) for v in by_topic.values())
            st['micro'] = w / t if t else float('nan')
            res[p] = st
    return res


results = {}
for tag, rows, measures in [
    ('table1_gpt4o_bm25', GPT_ROWS, ['nugget', 'pairwise']),
    ('table3_qwen3_bm25', QWEN_ROWS, ['pairwise']),
]:
    results[tag] = {}
    for label, gen_cfg, ret_cfg in rows:
        results[tag][label] = {m: row_stats(m, gen_cfg, ret_cfg) for m in measures}


def cell(s: dict) -> str:
    if s['n'] == 0:
        return 'n/a'
    point = s.get('micro', s['mean'])
    flag = '*' if abs(point - s['mean']) >= 0.0005 else ''
    return f'{point:.3f}{flag} [{s["lo"]:.3f}, {s["hi"]:.3f}]'


def emit(tag: str, measure: str, title: str) -> list[str]:
    lines = [f'### {title}', '',
             '| QV x Ans | n topics | GEN | RAG | RET |', '|---|---|---|---|---|']
    for label, per_measure in results[tag].items():
        if measure not in per_measure:
            continue
        r = per_measure[measure]
        n = max(v['n'] for v in r.values())
        lines.append(f'| {label} | {n} | ' +
                     ' | '.join(cell(r[p]) if p in r else 'n/a' for p in PARADIGMS) + ' |')
    lines.append('')
    return lines


md = [
    '# 95% confidence intervals for Tables 1-3', '',
    f'Percentile bootstrap, {args.n_boot} resamples, seed {args.seed}, alpha={args.alpha}.',
    'The resampling unit is the **topic**: query variants within a topic share a',
    'gold-nugget set and an information need, so they are not independent draws.',
    'Per-topic values are formed first (averaging over variants for nugget recall,',
    'pooling a topic\'s head-to-head comparisons for Borda), then topics are resampled.',
    '',
    'Point estimates are the published (micro-averaged) values: the paper pools all',
    'head-to-head comparisons, so a topic with a missing comparison carries less',
    'weight than it does in the topic-level mean the bootstrap resamples. A `*`',
    'marks a cell where the two averagings differ by >=0.0005; the gap is at most',
    '0.006 and occurs only in the two configs with an incomplete topic',
    '(big_big/politics-22, qwen_nothink_mini_big/politics-12).',
    '',
    '## Table 1 / Table 2 (BM25 block) / Table 3 (GPT-4o block)', '',
]
md += emit('table1_gpt4o_bm25', 'nugget', 'Nugget recall')
md += emit('table1_gpt4o_bm25', 'pairwise', 'Pairwise Borda win rate')
md += ['## Table 3, Qwen3 block', '']
md += emit('table3_qwen3_bm25', 'pairwise', 'Pairwise Borda win rate')
md += [
    '## Not computable', '',
    'Table 2\'s Contriever block has no nuggetized pairwise run on disk:',
    '`codec/pairwise_nuggetized/` contains only the four BM25 GPT-4o configs and the',
    'four Qwen3 configs. `codec/pairwise/dense_*` exists but was judged by GPT-4o on',
    'raw (non-nuggetized) outputs and reports different win rates, so it is not the',
    'source of those numbers. Re-running `13_pairwise_nuggetized.py` on the dense',
    'configs would be needed.',
    '',
]

Path(args.out_md).write_text('\n'.join(md), encoding='utf-8')
out_json = Path(args.out_json)
out_json.parent.mkdir(parents=True, exist_ok=True)
out_json.write_text(json.dumps(results, indent=2), encoding='utf-8')

for line in md:
    print(line)
print(f'Wrote {args.out_md}')
print(f'Wrote {args.out_json}')
