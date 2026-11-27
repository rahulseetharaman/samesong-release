"""
Inter-judge agreement between the two nuggetized pairwise preference runs:

  A. codec/pairwise_nuggetized            (judge: glm-4.7-flashx)
  B. codec/pairwise_nuggetized_prometheus (judge: prometheus2 via ollama)

Prometheus has only a subset of configs/topics, so agreement is computed on the
intersection of (config, topic, query, paradigm_a, paradigm_b) items.

Usage:
    python codec/pairwise_judge_agreement.py
"""
import json
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

parser = ArgumentParser()
parser.add_argument('--dir_a', type=str, default='codec/pairwise_nuggetized')
parser.add_argument('--dir_b', type=str, default='codec/pairwise_nuggetized_prometheus')
parser.add_argument('--label_a', type=str, default='nuggetized (GLM-4.7-FlashX)')
parser.add_argument('--label_b', type=str, default='nuggetized (Prometheus-2)')
parser.add_argument('--out_json', type=str, default='codec/correlation/pairwise_judge_agreement.json')
parser.add_argument('--out_md', type=str, default='codec/PAIRWISE_JUDGE_AGREEMENT.md')
args = parser.parse_args()


def load_run(root: Path) -> dict[tuple, str]:
    """Map (config, topic_id, query, paradigm_a, paradigm_b) -> winner."""
    out = {}
    for path in sorted(root.glob('*/*.json')):
        data = json.loads(path.read_text(encoding='utf-8'))
        config = data.get('config') or path.parent.name
        topic_id = data.get('topic_id') or path.stem
        for comp in data.get('comparisons', []):
            key = (config, topic_id, comp['query'],
                   comp['paradigm_a'], comp['paradigm_b'])
            out[key] = comp['winner']
    return out


def cohen_kappa(pairs: list[tuple[str, str]]) -> float:
    """Cohen's kappa over a list of (label_a, label_b)."""
    n = len(pairs)
    if n == 0:
        return float('nan')
    labels = sorted({l for p in pairs for l in p})
    obs = sum(1 for a, b in pairs if a == b) / n
    ca = Counter(a for a, _ in pairs)
    cb = Counter(b for _, b in pairs)
    exp = sum((ca[l] / n) * (cb[l] / n) for l in labels)
    if exp == 1.0:
        return float('nan')
    return (obs - exp) / (1 - exp)


def gwet_ac1(pairs: list[tuple[str, str]]) -> float:
    """Gwet's AC1 -- robust to the skewed marginals kappa punishes."""
    n = len(pairs)
    if n == 0:
        return float('nan')
    labels = sorted({l for p in pairs for l in p})
    q = len(labels)
    if q < 2:
        return float('nan')
    obs = sum(1 for a, b in pairs if a == b) / n
    ca = Counter(a for a, _ in pairs)
    cb = Counter(b for _, b in pairs)
    pi = {l: (ca[l] / n + cb[l] / n) / 2 for l in labels}
    exp = sum(p * (1 - p) for p in pi.values()) / (q - 1)
    if exp == 1.0:
        return float('nan')
    return (obs - exp) / (1 - exp)


def summarize(pairs: list[tuple[str, str]]) -> dict:
    n = len(pairs)
    agree = sum(1 for a, b in pairs if a == b)
    ca = Counter(a for a, _ in pairs)
    cb = Counter(b for _, b in pairs)
    return {
        'n': n,
        'agree': agree,
        'raw_agreement': agree / n if n else float('nan'),
        'cohen_kappa': cohen_kappa(pairs),
        'gwet_ac1': gwet_ac1(pairs),
        'a_pct_A': ca['A'] / n if n else float('nan'),
        'b_pct_A': cb['A'] / n if n else float('nan'),
    }


run_a = load_run(Path(args.dir_a))
run_b = load_run(Path(args.dir_b))
shared = sorted(set(run_a) & set(run_b))

pairs_all = [(run_a[k], run_b[k]) for k in shared]

by_config = defaultdict(list)
by_pairtype = defaultdict(list)
for k in shared:
    config, _topic, _q, pa, pb = k
    by_config[config].append((run_a[k], run_b[k]))
    by_pairtype[f'{pa}_vs_{pb}'].append((run_a[k], run_b[k]))

confusion = Counter(pairs_all)

# Both judges default to verdict "A" (the first-presented paradigm; no run in
# this repo counterbalances order -- see judge_order_diagnostic.py). Most of the
# raw agreement is therefore just two judges echoing the input order. The honest
# question is whether they agree when one of them *deviates* from that default.
n_a_dev = sum(1 for a, _ in pairs_all if a == 'B')
n_b_dev = sum(1 for _, b in pairs_all if b == 'B')
both_dev = confusion[('B', 'B')]
either_dev = [p for p in pairs_all if 'B' in p]
deviation = {
    'n_a_deviates': n_a_dev,
    'n_b_deviates': n_b_dev,
    'n_both_deviate': both_dev,
    'b_follows_when_a_deviates': both_dev / n_a_dev if n_a_dev else float('nan'),
    'a_follows_when_b_deviates': both_dev / n_b_dev if n_b_dev else float('nan'),
    'jaccard_on_deviations': both_dev / len(either_dev) if either_dev else float('nan'),
}

results = {
    'dir_a': args.dir_a,
    'dir_b': args.dir_b,
    'label_a': args.label_a,
    'label_b': args.label_b,
    'coverage': {
        'items_a': len(run_a),
        'items_b': len(run_b),
        'items_shared': len(shared),
        'configs_a': sorted({k[0] for k in run_a}),
        'configs_b': sorted({k[0] for k in run_b}),
        'configs_shared': sorted({k[0] for k in shared}),
        'topics_shared': len({(k[0], k[1]) for k in shared}),
    },
    'overall': summarize(pairs_all),
    'by_config': {c: summarize(v) for c, v in sorted(by_config.items())},
    'by_pair_type': {p: summarize(v) for p, v in sorted(by_pairtype.items())},
    'confusion': {f'{a}|{b}': n for (a, b), n in sorted(confusion.items())},
    'deviation_from_input_order': deviation,
}

out_json = Path(args.out_json)
out_json.parent.mkdir(parents=True, exist_ok=True)
out_json.write_text(json.dumps(results, indent=2), encoding='utf-8')


def fmt(v, nd=3):
    return 'n/a' if v != v else f'{v:.{nd}f}'


def table(title, d):
    lines = [f'### {title}', '',
             '| Stratum | N | Agree | Raw agreement | Cohen kappa | Gwet AC1 |',
             '|---|---|---|---|---|---|']
    for k, s in d.items():
        lines.append(f'| {k} | {s["n"]} | {s["agree"]} | {fmt(s["raw_agreement"])} | '
                     f'{fmt(s["cohen_kappa"])} | {fmt(s["gwet_ac1"])} |')
    lines.append('')
    return lines


cov = results['coverage']
ov = results['overall']
md = [
    '# Inter-judge agreement: nuggetized pairwise preference', '',
    f'- Judge A: **{args.label_a}** (`{args.dir_a}`) -- {cov["items_a"]} comparisons',
    f'- Judge B: **{args.label_b}** (`{args.dir_b}`) -- {cov["items_b"]} comparisons',
    f'- Shared items: **{cov["items_shared"]}** across {len(cov["configs_shared"])} configs '
    f'({", ".join(cov["configs_shared"])}), {cov["topics_shared"]} config-topic cells',
    f'- Configs only in A: {sorted(set(cov["configs_a"]) - set(cov["configs_b"])) or "none"}',
    '',
    '## Overall', '',
    f'- Raw agreement: **{fmt(ov["raw_agreement"])}** ({ov["agree"]}/{ov["n"]})',
    f'- Cohen kappa: **{fmt(ov["cohen_kappa"])}**',
    f'- Gwet AC1: **{fmt(ov["gwet_ac1"])}**',
    f'- Share of "A wins" verdicts: judge A {fmt(ov["a_pct_A"])}, judge B {fmt(ov["b_pct_A"])}',
    '',
    '### Confusion (A verdict | B verdict)', '',
    '| A | B | count |', '|---|---|---|',
]
for (a, b), n in sorted(confusion.items()):
    md.append(f'| {a} | {b} | {n} |')
md += [
    '',
    '## Agreement away from the default verdict', '',
    'Neither run counterbalances presentation order (`judge_order_diagnostic.py`):',
    'paradigms are always shown in the fixed order gen, rag, ret, so verdict "A" is',
    'also "echo the input order". Raw agreement mostly measures both judges doing that.',
    'Restricted to the items where a judge broke from the default:', '',
    f'- Judge A picked B on {deviation["n_a_deviates"]} items; judge B agreed on '
    f'{deviation["n_both_deviate"]} ({fmt(deviation["b_follows_when_a_deviates"])})',
    f'- Judge B picked B on {deviation["n_b_deviates"]} items; judge A agreed on '
    f'{deviation["n_both_deviate"]} ({fmt(deviation["a_follows_when_b_deviates"])})',
    f'- Jaccard overlap on "B" verdicts: {fmt(deviation["jaccard_on_deviations"])}',
    '',
]
md += table('By config', results['by_config'])
md += table('By paradigm pair', results['by_pair_type'])

Path(args.out_md).write_text('\n'.join(md), encoding='utf-8')

print(f'Judge A: {args.label_a}  ({cov["items_a"]} comparisons)')
print(f'Judge B: {args.label_b}  ({cov["items_b"]} comparisons)')
print(f'Shared:  {cov["items_shared"]} comparisons, configs={cov["configs_shared"]}')
print()
print(f'Raw agreement : {fmt(ov["raw_agreement"])} ({ov["agree"]}/{ov["n"]})')
print(f'Cohen kappa   : {fmt(ov["cohen_kappa"])}')
print(f'Gwet AC1      : {fmt(ov["gwet_ac1"])}')
print(f'%A verdicts   : judgeA={fmt(ov["a_pct_A"])}  judgeB={fmt(ov["b_pct_A"])}')
print()
print('Confusion:', dict(confusion))
print(f'Judge A deviated from input order on {deviation["n_a_deviates"]} items; '
      f'B agreed on {deviation["n_both_deviate"]} ({fmt(deviation["b_follows_when_a_deviates"])})')
print(f'Judge B deviated from input order on {deviation["n_b_deviates"]} items; '
      f'A agreed on {deviation["n_both_deviate"]} ({fmt(deviation["a_follows_when_b_deviates"])})')
print(f'Jaccard on "B" verdicts: {fmt(deviation["jaccard_on_deviations"])}')
print()
for name, d in (('By config', results['by_config']), ('By paradigm pair', results['by_pair_type'])):
    print(name)
    for k, s in d.items():
        print(f'  {k:<28} n={s["n"]:<4} raw={fmt(s["raw_agreement"])} '
              f'kappa={fmt(s["cohen_kappa"])} ac1={fmt(s["gwet_ac1"])}')
    print()
print(f'Wrote {args.out_json}')
print(f'Wrote {args.out_md}')
