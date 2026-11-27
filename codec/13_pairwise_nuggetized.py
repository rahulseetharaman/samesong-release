"""
Pairwise preference evaluation on nuggetized outputs.

Instead of comparing raw gen/ret/rag answers directly, this script compares
their nuggetized representations (extracted by 12_extract_nuggets_from_outputs.py).
This puts all paradigms on equal footing for fair comparison.

Uses PRP (Pairwise Ranking Prompting) with allpairs ranking via the Z.AI
OpenAI-compatible endpoint.

Usage:
    python codec/13_pairwise_nuggetized.py \
      --nuggets_gen codec/glm4/nuggets_gen_big_big.json \
      --nuggets_ret codec/glm4/nuggets_ret_big.json \
      --nuggets_rag codec/glm4/nuggets_rag_big_big.json \
      --output_dir codec/pairwise_nuggetized/big_big \
      --config big_big
"""
import json
import os
from argparse import ArgumentParser
from collections import defaultdict
from itertools import combinations
from pathlib import Path

from dotenv import load_dotenv
from prp import PairwiseRankingPrompting

load_dotenv()

parser = ArgumentParser()
parser.add_argument('--nuggets_gen', type=str, required=True,
                    help='Nuggets JSON for gen paradigm')
parser.add_argument('--nuggets_ret', type=str, required=True,
                    help='Nuggets JSON for ret paradigm')
parser.add_argument('--nuggets_rag', type=str, required=True,
                    help='Nuggets JSON for rag paradigm')
parser.add_argument('--output_dir', type=str, required=True,
                    help='Output directory for pairwise results')
parser.add_argument('--config', type=str, required=True,
                    help='Config label (e.g. big_big)')
parser.add_argument('--model', type=str, default='glm-4.7-flashx',
                    help='Model for pairwise judging')
parser.add_argument('--base_url', type=str,
                    default='https://api.z.ai/api/paas/v4/',
                    help='API base URL (Z.AI or Ollama)')
parser.add_argument('--api_key', type=str, default=None,
                    help='API key (auto-detected: "ollama" for localhost, ZAI_API_KEY otherwise)')
args = parser.parse_args()

OUTPUT_DIR = Path(args.output_dir)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PARADIGMS = ['gen', 'rag', 'ret']
PARADIGM_LABELS = {'gen': 'Generation', 'rag': 'RAG', 'ret': 'Retrieval'}


def load_nuggets(path: str) -> dict[str, dict]:
    records = json.loads(Path(path).read_text(encoding='utf-8'))
    return {r['qid']: r for r in records}


def nuggets_to_text(record: dict) -> str:
    lines = []
    for i, n in enumerate(record['nuggets'], 1):
        lines.append(f'{i}. [{n["importance"]}] {n["text"]}')
    return '\n'.join(lines)


nuggets_by_paradigm = {
    'gen': load_nuggets(args.nuggets_gen),
    'ret': load_nuggets(args.nuggets_ret),
    'rag': load_nuggets(args.nuggets_rag),
}

all_qids = sorted(
    set(nuggets_by_paradigm['gen'].keys())
    & set(nuggets_by_paradigm['ret'].keys())
    & set(nuggets_by_paradigm['rag'].keys())
)

def resolve_api_key(api_key: str | None, base_url: str) -> str | None:
    if api_key is not None:
        return api_key
    if 'localhost' in base_url or '127.0.0.1' in base_url:
        return 'ollama'
    return os.environ.get('ZAI_API_KEY')

api_key = resolve_api_key(args.api_key, args.base_url)
reranker = PairwiseRankingPrompting(
    model_name=args.model,
    api_key=api_key,
    base_url=args.base_url,
    completion_kwargs={'temperature': 0.0, 'max_tokens': 50},
)

pairs = list(combinations(PARADIGMS, 2))

print(f'Config: {args.config}')
print(f'Model: {args.model} (via Z.AI)')
print(f'Topics: {len(all_qids)}')
print(f'Pairs: {[(PARADIGM_LABELS[a], PARADIGM_LABELS[b]) for a, b in pairs]}')
print()

all_results = {}
topic_h2h = {}
global_h2h = defaultdict(lambda: defaultdict(lambda: {'wins': 0, 'losses': 0, 'ties': 0}))

for topic_id in all_qids:
    out_path = OUTPUT_DIR / f'{topic_id}.json'

    if out_path.exists():
        cached = json.loads(out_path.read_text(encoding='utf-8'))
        all_results[topic_id] = cached
        th2h = defaultdict(lambda: {'wins_a': 0, 'wins_b': 0, 'ties': 0})
        for comp in cached.get('comparisons', []):
            pa, pb, w = comp['paradigm_a'], comp['paradigm_b'], comp['winner']
            key = (pa, pb)
            if w == 'A':
                th2h[key]['wins_a'] += 1
                global_h2h[pa][pb]['wins'] += 1
                global_h2h[pb][pa]['losses'] += 1
            elif w == 'B':
                th2h[key]['wins_b'] += 1
                global_h2h[pb][pa]['wins'] += 1
                global_h2h[pa][pb]['losses'] += 1
            else:
                th2h[key]['ties'] += 1
                global_h2h[pa][pb]['ties'] += 1
                global_h2h[pb][pa]['ties'] += 1
        topic_h2h[topic_id] = dict(th2h)
        print(f'{topic_id}: cached')
        continue

    query = nuggets_by_paradigm['gen'][topic_id]['query']

    paradigm_texts = {}
    active_paradigms = []
    for p in PARADIGMS:
        rec = nuggets_by_paradigm[p].get(topic_id)
        if rec and rec['nuggets']:
            paradigm_texts[p] = nuggets_to_text(rec)
            active_paradigms.append(p)

    if len(active_paradigms) < 2:
        print(f'{topic_id}: insufficient data, skipping')
        continue

    active_pairs = [(a, b) for a, b in pairs
                    if a in active_paradigms and b in active_paradigms]

    paradigm_answers = [(p, paradigm_texts[p]) for p in active_paradigms]
    documents = [ans for _, ans in paradigm_answers]
    ranked_docs = reranker.rerank(query, documents, method='allpairs')

    rank_map = {}
    for rank, doc in enumerate(ranked_docs):
        if doc not in rank_map:
            rank_map[doc] = rank

    paradigm_ranks = {p: rank_map.get(ans, len(ranked_docs))
                      for p, ans in paradigm_answers}

    comparisons = []
    for pa, pb in active_pairs:
        if pa not in paradigm_ranks or pb not in paradigm_ranks:
            continue
        if paradigm_ranks[pa] < paradigm_ranks[pb]:
            winner = 'A'
        elif paradigm_ranks[pb] < paradigm_ranks[pa]:
            winner = 'B'
        else:
            winner = 'TIE'
        comparisons.append({
            'query': query,
            'paradigm_a': pa,
            'paradigm_b': pb,
            'rank_a': paradigm_ranks[pa],
            'rank_b': paradigm_ranks[pb],
            'winner': winner,
        })

    th2h = defaultdict(lambda: {'wins_a': 0, 'wins_b': 0, 'ties': 0})
    for comp in comparisons:
        pa, pb, w = comp['paradigm_a'], comp['paradigm_b'], comp['winner']
        key = (pa, pb)
        if w == 'A':
            th2h[key]['wins_a'] += 1
            global_h2h[pa][pb]['wins'] += 1
            global_h2h[pb][pa]['losses'] += 1
        elif w == 'B':
            th2h[key]['wins_b'] += 1
            global_h2h[pb][pa]['wins'] += 1
            global_h2h[pa][pb]['losses'] += 1
        else:
            th2h[key]['ties'] += 1
            global_h2h[pa][pb]['ties'] += 1
            global_h2h[pb][pa]['ties'] += 1
    topic_h2h[topic_id] = dict(th2h)

    topic_result = {
        'topic_id': topic_id,
        'config': args.config,
        'judge_model': args.model,
        'num_comparisons': len(comparisons),
        'head_to_head': {
            f'{pa}_vs_{pb}': dict(th2h[(pa, pb)])
            for pa, pb in active_pairs
        },
        'comparisons': comparisons,
    }
    all_results[topic_id] = topic_result
    out_path.write_text(json.dumps(topic_result, indent=2, ensure_ascii=False),
                        encoding='utf-8')
    print(f'{topic_id}: {len(comparisons)} comparisons')


# === Reporting ===
print(f'\n{"="*60}')
print(f'NUGGETIZED PAIRWISE RESULTS — config={args.config}')
print(f'Judge: {args.model} (PRP allpairs) | Topics: {len(all_results)}')
print(f'{"="*60}')

print(f'\n--- Overall Head-to-Head ---')
for pa, pb in pairs:
    la, lb = PARADIGM_LABELS[pa], PARADIGM_LABELS[pb]
    rec = global_h2h[pa][pb]
    total = rec['wins'] + rec['losses'] + rec['ties']
    if total == 0:
        continue
    wr_a = (rec['wins'] + 0.5 * rec['ties']) / total
    print(f'{la:>12} vs {lb:<12}: '
          f'{la} wins {rec["wins"]:>4}, {lb} wins {rec["losses"]:>4}, '
          f'ties {rec["ties"]:>4}  |  '
          f'{la} win rate: {wr_a:.3f}')

print(f'\n--- Overall Borda Ranking ---')
borda = defaultdict(float)
total_comparisons = defaultdict(int)
for pa in PARADIGMS:
    for pb in PARADIGMS:
        if pa == pb:
            continue
        rec = global_h2h[pa][pb]
        borda[pa] += rec['wins'] + 0.5 * rec['ties']
        total_comparisons[pa] += rec['wins'] + rec['losses'] + rec['ties']

ranking = sorted(PARADIGMS,
                 key=lambda p: borda[p] / max(1, total_comparisons[p]),
                 reverse=True)
print(f'{"Paradigm":<15} {"Borda":>8} {"Total":>8} {"Win Rate":>10}')
for p in ranking:
    tc = total_comparisons[p]
    wr = borda[p] / tc if tc > 0 else 0
    print(f'{PARADIGM_LABELS[p]:<15} {borda[p]:>8.1f} {tc:>8} {wr:>10.4f}')

print(f'\n--- Per-Topic Winner ---')
paradigm_topic_wins = defaultdict(int)
for topic_id in sorted(all_results.keys()):
    tb = defaultdict(float)
    tc = defaultdict(int)
    th = topic_h2h.get(topic_id, {})
    for (pa, pb), rec in th.items():
        tb[pa] += rec['wins_a'] + 0.5 * rec['ties']
        tb[pb] += rec['wins_b'] + 0.5 * rec['ties']
        tc[pa] += rec['wins_a'] + rec['wins_b'] + rec['ties']
        tc[pb] += rec['wins_a'] + rec['wins_b'] + rec['ties']
    topic_ranking = sorted(PARADIGMS, key=lambda p: tb[p], reverse=True)
    winner = topic_ranking[0]
    paradigm_topic_wins[winner] += 1
    rates = '  '.join(f'{PARADIGM_LABELS[p]}: {tb[p]/max(1,tc[p]):.2f}'
                      for p in topic_ranking)
    print(f'  {topic_id:<20} winner={PARADIGM_LABELS[winner]:<12} {rates}')

print(f'\n--- Topics Won by Paradigm ---')
for p in ranking:
    print(f'  {PARADIGM_LABELS[p]:<15} {paradigm_topic_wins[p]:>3} / '
          f'{len(all_results)} topics')

summary = {
    'config': args.config,
    'judge_model': args.model,
    'ranking_method': 'prp_allpairs_nuggetized',
    'num_topics': len(all_results),
    'overall_head_to_head': {
        f'{pa}_vs_{pb}': {
            f'{PARADIGM_LABELS[pa]}_wins': global_h2h[pa][pb]['wins'],
            f'{PARADIGM_LABELS[pb]}_wins': global_h2h[pa][pb]['losses'],
            'ties': global_h2h[pa][pb]['ties'],
        }
        for pa, pb in pairs
    },
    'borda_ranking': [
        {'paradigm': PARADIGM_LABELS[p],
         'borda': borda[p],
         'total': total_comparisons[p],
         'win_rate': borda[p] / max(1, total_comparisons[p])}
        for p in ranking
    ],
    'topics_won': {PARADIGM_LABELS[p]: paradigm_topic_wins[p] for p in PARADIGMS},
}
summary_path = OUTPUT_DIR / 'summary.json'
summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                        encoding='utf-8')
print(f'\nSaved summary to {summary_path}')
print(f'Total PRP token usage: {reranker.get_token_count()}')


if __name__ == '__main__':
    pass
