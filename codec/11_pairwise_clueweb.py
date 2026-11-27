"""
Pairwise preference evaluation for ClueWeb (TREC Web Track) data.

Uses PRP (Pairwise Ranking Prompting) library with allpairs ranking.
Supports OpenAI and Ollama backends.

Three paradigms compared:
  - Generation: LLM-only answers (records/gen)
  - RAG: retrieval-augmented generation (done/rag/docs/top_2)
  - Retrieval: raw retrieved document segments extracted from RAG prompts

Usage:
    # OpenAI backend (gpt-4o judge, default)
    python codec/11_pairwise_clueweb.py \
      --config cw09_big_big --model gpt-4o \
      --output_dir codec/pairwise_clueweb

    # Ollama backend
    python codec/11_pairwise_clueweb.py \
      --config cw09_big_big --model qwen3:8b \
      --output_dir codec/pairwise_clueweb

    Configs: cw09_big_big, cw09_big_mini, cw09_mini_big, cw09_mini_mini,
             cw12_big_big, cw12_big_mini, cw12_mini_big, cw12_mini_mini
"""
import json
import os
import re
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
                    help='Config to evaluate (e.g. cw09_big_big)')
parser.add_argument('--data_root', type=str, default='data/trec_web',
                    help='Root directory for ClueWeb data')
parser.add_argument('--model', type=str, default='gpt-4o',
                    help='LLM model name for judging')
parser.add_argument('--base_url', type=str,
                    default='https://us.api.openai.com/v1',
                    help='API base URL (OpenAI or Ollama)')
parser.add_argument('--api_key', type=str, default=None,
                    help='API key (auto-detected: "ollama" for localhost, OPENAI_API_KEY otherwise)')
parser.add_argument('--output_dir', type=str, default='codec/pairwise_clueweb')
parser.add_argument('--max_ret_tokens', type=int, default=512,
                    help='Max tokens for retrieval answer truncation')
args = parser.parse_args()

DATA_ROOT = Path(args.data_root)
OUTPUT_DIR = Path(args.output_dir) / args.config
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PARADIGMS = ['gen', 'rag', 'ret']
PARADIGM_LABELS = {'gen': 'Generation', 'rag': 'RAG', 'ret': 'Retrieval'}

ANSWER_MODEL_MAP = {
    'big_big': 'gpt-4o', 'big_mini': 'gpt-4o-mini',
    'mini_big': 'gpt-4o', 'mini_mini': 'gpt-4o-mini',
}


def resolve_api_key(api_key, base_url):
    if api_key is not None:
        return api_key
    if 'localhost' in base_url or '127.0.0.1' in base_url:
        return 'ollama'
    return os.environ.get('OPENAI_API_KEY')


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


def get_dataset(config: str) -> str:
    return config.split('_')[0]


def get_model_suffix(config: str) -> str:
    parts = config.split('_')
    return f'{parts[1]}_{parts[2]}'


def get_description_file(config: str) -> Path:
    ds = get_dataset(config)
    return DATA_ROOT / 'data' / 'description' / f'{ds}.json'


def extract_docs_from_rag_prompt(prompt_content: str) -> str:
    segments = re.findall(
        r'Segment:\s*(.*?)(?=\n\[\d+\] DocID:|\nQuery:|\Z)',
        prompt_content, re.DOTALL,
    )
    return '\n\n'.join(seg.strip() for seg in segments)


def load_topic_answers(config: str, topic_num: int, max_ret_tokens: int):
    """Load answers from all 3 paradigms for a topic."""
    model_suffix = get_model_suffix(config)
    ans_model = ANSWER_MODEL_MAP[model_suffix]
    answers = {}
    queries = None

    gen_path = DATA_ROOT / 'data' / 'records' / 'gen' / config / f'set_{topic_num}.json'
    if gen_path.exists():
        data = json.loads(gen_path.read_text(encoding='utf-8'))
        gen_queries = [item['query'] for item in data]
        gen_answers = [item['answer'] for item in data]
        queries = gen_queries
        answers['gen'] = dict(zip(gen_queries, gen_answers))

    rag_path = DATA_ROOT / 'done' / 'rag' / 'docs' / 'top_2' / ans_model / config / f'set_{topic_num}.json'
    if rag_path.exists():
        data = json.loads(rag_path.read_text(encoding='utf-8'))
        rag_queries = [item['query']['text'] for item in data]
        rag_answers = [item['pair']['answer'] for item in data]
        if queries is None:
            queries = rag_queries
        answers['rag'] = dict(zip(rag_queries, rag_answers))

    ret_path = DATA_ROOT / 'done' / 'rag' / 'docs' / 'top_5' / ans_model / config / f'set_{topic_num}.json'
    if ret_path.exists():
        ret_data = json.loads(ret_path.read_text(encoding='utf-8'))
        if ret_data and isinstance(ret_data[0], list):
            ret_data = ret_data[0]
        ret_queries = [item['query']['text'] for item in ret_data]
        ret_answers = []
        for item in ret_data:
            doc_text = extract_docs_from_rag_prompt(item['pair']['prompt'][1]['content'])
            ret_answers.append(truncate(doc_text, max_ret_tokens))
        if queries is None:
            queries = ret_queries
        answers['ret'] = dict(zip(ret_queries, ret_answers))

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
    desc_file = get_description_file(config)
    descriptions = json.loads(desc_file.read_text(encoding='utf-8'))
    topic_desc_map = {item['number']: item['description'] for item in descriptions}

    model_suffix = get_model_suffix(config)
    ans_model = ANSWER_MODEL_MAP[model_suffix]
    gen_dir = DATA_ROOT / 'data' / 'records' / 'gen' / config
    rag_dir = DATA_ROOT / 'done' / 'rag' / 'docs' / 'top_2' / ans_model / config
    ret_dir = DATA_ROOT / 'done' / 'rag' / 'docs' / 'top_5' / ans_model / config

    topic_nums = set()
    for d in [gen_dir, rag_dir, ret_dir]:
        if d.exists():
            for f in d.glob('set_*.json'):
                topic_nums.add(int(f.stem.split('_')[1]))
    topic_nums = sorted(topic_nums)

    pairs = list(combinations(PARADIGMS, 2))
    print(f'Config: {config}')
    print(f'Model: {args.model} (via {args.base_url})')
    print(f'Paradigms: {PARADIGMS}')
    print(f'Pairs: {[(PARADIGM_LABELS[a], PARADIGM_LABELS[b]) for a, b in pairs]}')
    print(f'Topics: {len(topic_nums)}')
    print()

    all_results = {}
    topic_h2h = {}
    global_h2h = defaultdict(lambda: defaultdict(lambda: {'wins': 0, 'losses': 0, 'ties': 0}))

    for topic_num in topic_nums:
        topic_id = f'set_{topic_num}'
        topic_desc = topic_desc_map.get(topic_num, '')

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

        queries, answers = load_topic_answers(config, topic_num, args.max_ret_tokens)
        if queries is None or len(answers) < 2:
            print(f'{topic_id}: insufficient data, skipping')
            continue

        active_paradigms = [p for p in PARADIGMS if p in answers]
        active_pairs = [(a, b) for a, b in pairs if a in active_paradigms and b in active_paradigms]

        comparisons = []
        for query in queries:
            paradigm_answers = [(p, answers[p][query])
                                for p in active_paradigms
                                if query in answers.get(p, {})]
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

        print(f'{topic_id} (topic {topic_num}): {len(comparisons)} comparisons '
              f'({len(queries)} variants)')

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
            'topic_num': topic_num,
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
