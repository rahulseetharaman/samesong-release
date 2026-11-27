"""
Validity checks for the LLM judges used in the Same Song evaluation.

Three independent lines of evidence, two of which test the judge against human
labels it never saw:

  1. Convergent validity (inter-judge). GLM-4 and Prometheus-2 independently
     assigned the SAME nuggets against the SAME answers. Agreement on the 3-way
     support / partial_support / not_support label.

  2. Construct validity (vs human qrels). For the retrieval paradigm the "answer"
     is the concatenated top-5 documents, so the human qrels say exactly how much
     relevant material was in front of the judge. A sensible judge should award
     more nugget support when a query variant retrieved better-judged documents.
     Measured WITHIN topic, across that topic's 10 query variants, so topic
     difficulty cannot drive the correlation.

  3. Discriminant validity. The judge must also separate things that differ.
     Reported as the paradigm ordering each judge produces.

Usage:
    python codec/judge_validity.py
"""
import json
import statistics
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

import ir_datasets
import numpy as np
from scipy.stats import kendalltau, spearmanr, ttest_1samp, wilcoxon

parser = ArgumentParser()
parser.add_argument('--codec_dir', type=str, default='codec')
parser.add_argument('--top_k', type=int, default=5)
parser.add_argument('--out_md', type=str, default='codec/JUDGE_VALIDITY.md')
parser.add_argument('--out_json', type=str, default='codec/correlation/judge_validity.json')
args = parser.parse_args()

CODEC = Path(args.codec_dir)
LABELS = ['support', 'partial_support', 'not_support']
PANELS = [('gen', c) for c in ('big_big', 'big_mini', 'mini_big', 'mini_mini')] + \
         [('rag', c) for c in ('big_big', 'big_mini', 'mini_big', 'mini_mini')] + \
         [('ret', c) for c in ('big', 'mini')]

results = {}


# ---------------------------------------------------------------- 1. inter-judge
def assignment_pairs():
    """(glm label, prometheus label) for every aligned nugget."""
    pairs, per_panel = [], defaultdict(list)
    for kind, cfg in PANELS:
        a_dir = CODEC / 'assignment_glm' / kind / cfg
        b_dir = CODEC / 'assignment_prometheus' / kind / cfg
        for a_path in sorted(a_dir.glob('assigned_*.json')):
            b_path = b_dir / a_path.name
            if not b_path.exists():
                continue
            ra = json.loads(a_path.read_text(encoding='utf-8'))
            rb = json.loads(b_path.read_text(encoding='utf-8'))
            if len(ra) != len(rb):
                continue
            for va, vb in zip(ra, rb):          # records are positionally aligned
                na, nb = va.get('nuggets') or [], vb.get('nuggets') or []
                bt = {n['text']: n['assignment'] for n in nb}
                for n in na:
                    if n['text'] in bt:
                        p = (n['assignment'], bt[n['text']])
                        pairs.append(p)
                        per_panel[f'{kind}/{cfg}'].append(p)
    return pairs, per_panel


def kappa(pairs, labels=LABELS, weights=None):
    n = len(pairs)
    if n == 0:
        return float('nan')
    idx = {l: i for i, l in enumerate(labels)}
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    if weights is None:
        w = lambda i, j: 1.0 if i == j else 0.0
    else:
        w = weights
    obs = sum(w(idx[a], idx[b]) for a, b in pairs) / n
    exp = sum((ca[x] / n) * (cb[y] / n) * w(idx[x], idx[y])
              for x in labels for y in labels)
    return (obs - exp) / (1 - exp) if exp != 1 else float('nan')


def linear_w(i, j):
    return 1 - abs(i - j) / (len(LABELS) - 1)


pairs, per_panel = assignment_pairs()
inter = {
    'n_nuggets': len(pairs),
    'raw_agreement': sum(1 for a, b in pairs if a == b) / len(pairs),
    'cohen_kappa': kappa(pairs),
    'linear_weighted_kappa': kappa(pairs, weights=linear_w),
    # the labels are ordered, so collapsing to "any support vs none" is the
    # decision the recall metric actually depends on
    'binary_any_support': None,
    'confusion': {f'{a}|{b}': n for (a, b), n in sorted(Counter(pairs).items())},
    'marginals_glm': {k: v / len(pairs) for k, v in Counter(a for a, _ in pairs).items()},
    'marginals_prometheus': {k: v / len(pairs) for k, v in Counter(b for _, b in pairs).items()},
}
bin_pairs = [('sup' if a != 'not_support' else 'no',
              'sup' if b != 'not_support' else 'no') for a, b in pairs]
inter['binary_any_support'] = {
    'raw_agreement': sum(1 for a, b in bin_pairs if a == b) / len(bin_pairs),
    'cohen_kappa': kappa(bin_pairs, labels=['no', 'sup']),
}
inter['by_panel'] = {
    k: {'n': len(v), 'raw': sum(1 for a, b in v if a == b) / len(v),
        'kappa': kappa(v), 'lin_kappa': kappa(v, weights=linear_w)}
    for k, v in sorted(per_panel.items())
}
results['inter_judge_assignment'] = inter


# ----------------------------------------------------- 2. construct validity
qrels = defaultdict(dict)
for r in ir_datasets.load('codec').qrels_iter():
    qrels[r.query_id][r.doc_id] = r.relevance


def dcg(gains):
    return sum(g / np.log2(i + 2) for i, g in enumerate(gains))


def ndcg_at_k(topic, docids, k):
    gains = [qrels[topic].get(d, 0) for d in docids[:k]]
    ideal = sorted(qrels[topic].values(), reverse=True)[:k]
    idl = dcg(ideal)
    return dcg(gains) / idl if idl > 0 else float('nan')


def recall_of(record):
    nug = record.get('nuggets') or []
    if not nug:
        return float('nan')
    s = sum(1 for x in nug if x['assignment'] == 'support')
    p = sum(1 for x in nug if x['assignment'] == 'partial_support')
    return (s + 0.5 * p) / len(nug)


def construct_rows(judge_root, ret_cfg, retrieval_dir):
    """Per (topic, variant): human nDCG@5 of what was retrieved vs judged recall."""
    rows = []
    a_dir = CODEC / judge_root / 'ret' / ret_cfg
    for r_path in sorted((CODEC / retrieval_dir).glob('*.json')):
        topic = r_path.stem
        a_path = a_dir / f'assigned_{topic}.json'
        if not a_path.exists():
            continue
        rdata = json.loads(r_path.read_text(encoding='utf-8'))
        adata = json.loads(a_path.read_text(encoding='utf-8'))
        if len(rdata) != len(adata):
            continue
        for rv, av in zip(rdata, adata):
            docids = [c['docid'] for c in rv.get('candidates', [])]
            nd = ndcg_at_k(topic, docids, args.top_k)
            mg = statistics.mean([qrels[topic].get(d, 0)
                                  for d in docids[:args.top_k]]) if docids else float('nan')
            rec = recall_of(av)
            if nd == nd and rec == rec:
                rows.append({'topic': topic, 'ndcg': nd, 'mean_grade': mg, 'recall': rec})
    return rows


construct = {}
for judge, root in (('glm', 'assignment_glm'), ('prometheus', 'assignment_prometheus')):
    per_judge = {}
    for ret_cfg, rdir in (('big', 'retrieval/big'), ('mini', 'retrieval/mini')):
        rows = construct_rows(root, ret_cfg, rdir)
        by_topic = defaultdict(list)
        for x in rows:
            by_topic[x['topic']].append(x)
        pooled_s, pooled_p = spearmanr([x['ndcg'] for x in rows],
                                       [x['recall'] for x in rows])
        taus = []
        for t, xs in by_topic.items():
            if len({x['ndcg'] for x in xs}) < 2 or len({x['recall'] for x in xs}) < 2:
                continue
            tv, _ = kendalltau([x['ndcg'] for x in xs], [x['recall'] for x in xs])
            if tv == tv:
                taus.append(tv)
        tstat, tp = ttest_1samp(taus, 0.0) if len(taus) > 1 else (float('nan'),) * 2
        try:
            _, wp = wilcoxon(taus)
        except ValueError:
            wp = float('nan')
        per_judge[ret_cfg] = {
            'n_points': len(rows), 'n_topics': len(by_topic),
            'pooled_spearman': float(pooled_s), 'pooled_p': float(pooled_p),
            'n_topics_tau_defined': len(taus),
            'mean_within_topic_tau': float(np.mean(taus)) if taus else float('nan'),
            'median_within_topic_tau': float(np.median(taus)) if taus else float('nan'),
            'pct_topics_positive': (sum(1 for t in taus if t > 0) / len(taus)) if taus else float('nan'),
            'ttest_p': float(tp), 'wilcoxon_p': float(wp),
        }
    construct[judge] = per_judge
results['construct_validity_retrieval'] = construct


# ------------------------------------------------------- 3. discriminant check
def panel_recall(root, kind, cfg):
    vals = []
    for p in sorted((CODEC / root / kind / cfg).glob('assigned_*.json')):
        rs = [recall_of(r) for r in json.loads(p.read_text(encoding='utf-8'))]
        rs = [v for v in rs if v == v]
        if rs:
            vals.append(statistics.mean(rs))
    return vals


ROWS = [('4o-mini x 4o-mini', 'mini_mini', 'mini'), ('4o-mini x 4o', 'mini_big', 'mini'),
        ('4o x 4o-mini', 'big_mini', 'big'), ('4o x 4o', 'big_big', 'big')]
disc = {}
for judge, root in (('glm', 'assignment_glm'), ('prometheus', 'assignment_prometheus')):
    rows_out = {}
    for label, cfg, rcfg in ROWS:
        means = {p: statistics.mean(panel_recall(root, p, rcfg if p == 'ret' else cfg))
                 for p in ('gen', 'rag', 'ret')}
        order = sorted(means, key=means.get, reverse=True)
        rows_out[label] = {'means': means, 'ordering': ' > '.join(order)}
    disc[judge] = rows_out
results['discriminant_ordering'] = disc

# -------------------------------------------------------------------- report
prev = json.loads((CODEC / 'correlation' / 'qrel_grade_agreement_codec.json')
                  .read_text(encoding='utf-8')) \
    if (CODEC / 'correlation' / 'qrel_grade_agreement_codec.json').exists() else None
results['pointwise_vs_qrels'] = prev


def f(v, nd=3):
    return 'n/a' if v is None or v != v else f'{v:.{nd}f}'


md = ['# Is the LLM judge doing a sensible job?', '',
      'Four checks. Two compare the judge against human labels it never saw; one',
      'compares two independent judges; one asks whether the judge discriminates.', '',
      '## 1. Convergent validity: two independent judges, same nuggets', '',
      'GLM-4 and Prometheus-2 assigned the same nugget set against the same answers,',
      f'{inter["n_nuggets"]} aligned nuggets over all 10 panels.', '',
      '| Statistic | Value |', '|---|---|',
      f'| Raw agreement (3-way) | {f(inter["raw_agreement"])} |',
      f'| Cohen kappa (3-way) | {f(inter["cohen_kappa"])} |',
      f'| Linear-weighted kappa | {f(inter["linear_weighted_kappa"])} |',
      f'| Raw agreement (any support vs none) | {f(inter["binary_any_support"]["raw_agreement"])} |',
      f'| Cohen kappa (any support vs none) | {f(inter["binary_any_support"]["cohen_kappa"])} |',
      '',
      f'Label marginals -- GLM: ' +
      ', '.join(f'{k} {v:.2f}' for k, v in sorted(inter['marginals_glm'].items())) +
      '; Prometheus: ' +
      ', '.join(f'{k} {v:.2f}' for k, v in sorted(inter['marginals_prometheus'].items())) + '.',
      '',
      '## 2. Construct validity: does judged recall track human qrels?', '',
      'For the retrieval paradigm the judged "answer" is the concatenated top-5',
      'documents, so human qrels state exactly how much relevant material the judge',
      'was shown. Within each topic, across its 10 query variants, correlate human',
      'nDCG@5 against the judge\'s nugget recall.', '',
      '| Judge | Panel | points | topics | mean within-topic tau | % topics positive | t-test p | pooled rho |',
      '|---|---|---|---|---|---|---|---|']
for judge, per in construct.items():
    for cfg, s in per.items():
        md.append(f'| {judge} | ret/{cfg} | {s["n_points"]} | {s["n_topics_tau_defined"]} | '
                  f'{f(s["mean_within_topic_tau"])} | {f(s["pct_topics_positive"])} | '
                  f'{f(s["ttest_p"], 4)} | {f(s["pooled_spearman"])} |')

md += ['', '## 3. Discriminant validity: paradigm ordering', '',
       '| Judge | Config | GEN | RAG | RET | Ordering |', '|---|---|---|---|---|---|']
for judge, rows_out in disc.items():
    for label, s in rows_out.items():
        m = s['means']
        md.append(f'| {judge} | {label} | {m["gen"]:.3f} | {m["rag"]:.3f} | '
                  f'{m["ret"]:.3f} | {s["ordering"]} |')

if prev:
    md += ['', '## 4. Pointwise relevance judge vs human qrels', '',
           f'From `qrel_grade_agreement.py`: {prev["n_pairs"]} judged (topic, doc) pairs '
           f'over {prev["n_topics"]} topics.', '']
md.append('')

Path(args.out_md).write_text('\n'.join(md), encoding='utf-8')
out_json = Path(args.out_json)
out_json.parent.mkdir(parents=True, exist_ok=True)
out_json.write_text(json.dumps(results, indent=2, default=str), encoding='utf-8')
print('\n'.join(md))
print(f'Wrote {args.out_md}\nWrote {args.out_json}')
