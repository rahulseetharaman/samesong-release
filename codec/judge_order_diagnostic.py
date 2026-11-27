"""
Position-bias diagnostic for the pairwise preference judges.

10_pairwise_preference.py always feeds answers to the reranker in the fixed
order PARADIGMS = ['gen', 'rag', 'ret'], and never re-runs a pair with the
positions swapped. So a judge that simply echoes the presented order is
indistinguishable from one that genuinely prefers gen over rag over ret.

This script reconstructs, per (topic, query variant), the ordering implied by
the three head-to-head outcomes, and reports how often each judge reproduces
the input order exactly. A judge at 100% is a no-op.

Usage:
    python codec/judge_order_diagnostic.py
"""
import json
import glob
import collections
from pathlib import Path

CODEC_DIR = Path(__file__).parent
DIRS = ['pairwise', 'pairwise_ollama', 'pairwise_prometheus',
        'pairwise_nuggetized', 'pairwise_nuggetized_prometheus']
INPUT_ORDER = ('genvrag=A', 'genvret=A', 'ragvret=A')  # == gen > rag > ret

print(f"{'directory':<34}{'judge':<28}{'n':>6}{'input order':>13}{'patterns':>10}")
print('-' * 91)

for d in DIRS:
    by_judge = collections.defaultdict(collections.Counter)
    for f in glob.glob(str(CODEC_DIR / d / '*' / '*.json')):
        try:
            data = json.loads(Path(f).read_text(encoding='utf-8'))
        except (json.JSONDecodeError, OSError):
            continue
        judge = data.get('judge_model', '?')
        by_query = collections.defaultdict(dict)
        for c in data.get('comparisons', []):
            by_query[c['query']][(c['paradigm_a'], c['paradigm_b'])] = c['winner']
        for _, cmps in by_query.items():
            key = tuple(sorted(f'{a}v{b}={w}' for (a, b), w in cmps.items()))
            by_judge[judge][key] += 1

    for judge, counts in by_judge.items():
        n = sum(counts.values())
        frac = counts[INPUT_ORDER] / n if n else 0.0
        flag = '  <-- degenerate' if frac > 0.99 else ''
        print(f'{d:<34}{judge:<28}{n:>6}{frac:>12.1%}{len(counts):>10}{flag}')

print("\nA judge reproducing the input order on ~100% of units carries no signal.")
print("Counterbalancing (running each pair in both orders) is what separates a")
print("genuine preference from an order effect; no run in this repo does that.")
