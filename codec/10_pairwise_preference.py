"""
Pairwise preference evaluation across Gen, RAG, and Retrieval paradigms.

Uses PRP (Pairwise Ranking Prompting) library with allpairs ranking.
Supports OpenAI and Ollama backends.

Configs follow the pattern: {prefix}_{qv_size}_{ans_size}
  - GPT:           big_big, big_mini, mini_big, mini_mini
  - Dense:         dense_big_big, dense_big_mini, ...
  - Qwen:          qwen_big_big, qwen_big_mini, ...
  - Qwen no-think: qwen_nothink_big_big, qwen_nothink_big_mini, ...

Usage:
    # Ollama backend
    python codec/10_pairwise_preference.py \
      --config big_big --model llama3.1:8b \
      --output_dir codec/pairwise

    # OpenAI backend
    python codec/10_pairwise_preference.py \
      --config big_big --model gpt-4o \
      --base_url https://api.openai.com/v1 \
      --output_dir codec/pairwise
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

import tiktoken
ENCODER = tiktoken.get_encoding('o200k_base')

parser = ArgumentParser()
parser.add_argument('--config', type=str, required=True,
                    help='Config to evaluate (e.g. big_big, dense_big_big, qwen_big_big)')
parser.add_argument('--model', type=str, default='gpt-4o',
                    help='LLM model name for judging')
parser.add_argument('--base_url', type=str,
                    default='https://us.api.openai.com/v1',
                    help='API base URL (OpenAI or Ollama)')
parser.add_argument('--api_key', type=str, default=None,
                    help='API key (auto-detected: "ollama" for localhost, OPENAI_API_KEY otherwise)')
parser.add_argument('--output_dir', type=str, default='codec/pairwise')
parser.add_argument('--top_k', type=int, default=2,
                    help='Top-k retrieved docs for retrieval answer')
parser.add_argument('--max_ret_tokens', type=int, default=512,
                    help='Max tokens for retrieval answer truncation')
args = parser.parse_args()

OUTPUT_DIR = Path(args.output_dir) / args.config
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CODEC = Path(__file__).parent

PARADIGMS = ['gen', 'rag', 'ret']
PARADIGM_LABELS = {'gen': 'Generation', 'rag': 'RAG', 'ret': 'Retrieval'}

GPT_ANSWER_MODELS = {'big': 'gpt-4o', 'mini': 'gpt-4o-mini'}
QWEN_ANSWER_MODELS = {
    'big': 'qwen3_32b', 'mini': 'qwen3_8b',
    '0.6b': 'qwen3_0.6b', '1.7b': 'qwen3_1.7b', '4b': 'qwen3_4b',
}


def parse_config(config: str) -> tuple[str, str, str]:
    """Parse config into (prefix, qv_size, ans_size)."""
    parts = config.split('_')
    ans_size = parts[-1]
    qv_size = parts[-2]
    prefix = '_'.join(parts[:-2]) if len(parts) > 2 else ''
    return prefix, qv_size, ans_size


def resolve_api_key(api_key: str | None, base_url: str) -> str | None:
    if api_key is not None:
        return api_key
    if 'localhost' in base_url or '127.0.0.1' in base_url:
        return 'ollama'
    return os.environ.get('OPENAI_API_KEY')


PREFIX, QV_SIZE, ANS_SIZE = parse_config(args.config)
IS_QWEN = PREFIX in ('qwen', 'qwen_nothink')
ANSWER_MODEL = (QWEN_ANSWER_MODELS if IS_QWEN else GPT_ANSWER_MODELS)[ANS_SIZE]
RETRIEVAL_VARIANT = f'{PREFIX}_{QV_SIZE}' if PREFIX else QV_SIZE
if PREFIX.startswith('qwen'):
    VARIANTS_DIR_NAME = f'variants_{PREFIX}_{QV_SIZE}'
else:
    VARIANTS_DIR_NAME = f'variants_{QV_SIZE}'

api_key = resolve_api_key(args.api_key, args.base_url)
reranker = PairwiseRankingPrompting(
    model_name=args.model,
    api_key=api_key,
    base_url=args.base_url,
    completion_kwargs={'temperature': 0.0, 'max_tokens': 50},
)


def truncate(text: str, limit: int) -> str:
    tokens = ENCODER.encode(text)
    return ENCODER.decode(tokens[:limit])


def get_answer_dir(paradigm: str) -> Path:
    if paradigm == 'gen':
        gen_dir = CODEC / 'gen' / args.config
        if not gen_dir.exists() and PREFIX and not PREFIX.startswith('qwen'):
            gen_dir = CODEC / 'gen' / f'{QV_SIZE}_{ANS_SIZE}'
        return gen_dir
    elif paradigm == 'rag':
        return CODEC / 'rag' / args.config / ANSWER_MODEL / 'retrieval' / RETRIEVAL_VARIANT
    else:
        return CODEC / 'retrieval' / RETRIEVAL_VARIANT


def unwrap_records(data):
    """Unwrap to a flat list of dicts: handle single dict, nested lists, etc."""
    if isinstance(data, dict):
        return [data]
    while isinstance(data, list) and len(data) > 0 and isinstance(data[0], list):
        data = data[0]
    return data


def load_topic_answers(topic_id: str, top_k: int, max_ret_tokens: int):
    """Load answers from all 3 paradigms for a topic. Returns (queries, {paradigm: {query: answer}})."""
    answers = {}
    queries = None

    for paradigm in PARADIGMS:
        fpath = get_answer_dir(paradigm) / f'{topic_id}.json'
        if not fpath.exists():
            continue
        data = unwrap_records(json.loads(fpath.read_text(encoding='utf-8')))

        if paradigm == 'ret':
            pq = [item['query']['text'] for item in data]
            pa = []
            for item in data:
                contexts = item['candidates'][:top_k]
                combined = '\n\n'.join(c['doc']['segment'] for c in contexts)
                pa.append(truncate(combined, max_ret_tokens))
        else:
            pq = [item['query']['text'] for item in data]
            pa = [item['answer'] for item in data]

        if queries is None:
            queries = pq
        answers[paradigm] = dict(zip(pq, pa))

    return queries, answers


def rank_answers(query: str, topic_desc: str,
                 paradigm_answers: list[tuple[str, str]]) -> dict[str, int]:
    """Rank paradigm answers using PRP allpairs. Returns {paradigm: rank}."""
    full_query = f'{topic_desc}\n\n{query}' if topic_desc else query
    documents = [ans for _, ans in paradigm_answers]
    ranked_docs = reranker.rerank(full_query, documents, method='allpairs')

    rank_map = {}
    for rank, doc in enumerate(ranked_docs):
        if doc not in rank_map:
            rank_map[doc] = rank

    return {p: rank_map.get(ans, len(ranked_docs))
            for p, ans in paradigm_answers}


def run():
    config = args.config
    variants_dir = CODEC / 'queries' / VARIANTS_DIR_NAME
    topic_files = sorted(variants_dir.glob('*.json'))

    pairs = list(combinations(PARADIGMS, 2))
    print(f'Config: {config}')
    print(f'Model: {args.model} (via {args.base_url})')
    print(f'Answer model: {ANSWER_MODEL} | Retrieval: {RETRIEVAL_VARIANT}')
    print(f'Paradigms: {PARADIGMS}')
    print(f'Pairs: {[(PARADIGM_LABELS[a], PARADIGM_LABELS[b]) for a, b in pairs]}')
    print(f'Topics: {len(topic_files)}')
    print()

    all_results = {}
    topic_h2h = {}
    global_h2h = defaultdict(lambda: defaultdict(lambda: {'wins': 0, 'losses': 0, 'ties': 0}))

    for topic_file in topic_files:
        topic_data = json.loads(topic_file.read_text(encoding='utf-8'))
        topic_id = topic_data['topic_id']
        topic_desc = topic_data.get('description', '')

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

        queries, answers = load_topic_answers(topic_id, args.top_k, args.max_ret_tokens)
        if queries is None or len(answers) < 2:
            print(f'{topic_id}: insufficient data, skipping')
            continue

        active_paradigms = [p for p in PARADIGMS if p in answers]
        active_pairs = [(a, b) for a, b in pairs if a in active_paradigms and b in active_paradigms]

        comparisons = []
        for query in queries:
            paradigm_answers = [(p, answers[p][query])
                                for p in active_paradigms if query in answers[p]]
            if len(paradigm_answers) < 2:
                continue

            paradigm_ranks = rank_answers(query, topic_desc, paradigm_answers)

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
                    'query': query, 'paradigm_a': pa, 'paradigm_b': pb,
                    'winner': winner,
                })

        print(f'{topic_id}: {len(comparisons)} comparisons ({len(queries)} variants)')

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
            'config': config,
            'judge_model': args.model,
            'num_queries': len(queries),
            'num_comparisons': len(comparisons),
            'head_to_head': {
                f'{pa}_vs_{pb}': dict(th2h[(pa, pb)])
                for pa, pb in active_pairs
            },
            'comparisons': comparisons,
        }
        all_results[topic_id] = topic_result
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(topic_result, indent=2, ensure_ascii=False), encoding='utf-8')

    # === Reporting ===
    print(f'\n{"="*60}')
    print(f'PAIRWISE PREFERENCE RESULTS — config={config}')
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

    ranking = sorted(PARADIGMS, key=lambda p: borda[p] / max(1, total_comparisons[p]), reverse=True)
    print(f'{"Paradigm":<15} {"Borda":>8} {"Total":>8} {"Win Rate":>10}')
    for p in ranking:
        tc = total_comparisons[p]
        wr = borda[p] / tc if tc > 0 else 0
        print(f'{PARADIGM_LABELS[p]:<15} {borda[p]:>8.1f} {tc:>8} {wr:>10.4f}')

    print(f'\n--- Per-Topic Paradigm Ranking ---')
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
        rates = '  '.join(f'{PARADIGM_LABELS[p]}: {tb[p]/max(1,tc[p]):.2f}' for p in topic_ranking)
        print(f'  {topic_id:<20} winner={PARADIGM_LABELS[winner]:<12} {rates}')

    print(f'\n--- Topics Won by Paradigm ---')
    for p in ranking:
        print(f'  {PARADIGM_LABELS[p]:<15} {paradigm_topic_wins[p]:>3} / {len(all_results)} topics')

    summary = {
        'config': config,
        'judge_model': args.model,
        'ranking_method': 'prp_allpairs',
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
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'\nSaved summary to {summary_path}')
    print(f'Total PRP token usage: {reranker.get_token_count()}')


if __name__ == '__main__':
    run()
