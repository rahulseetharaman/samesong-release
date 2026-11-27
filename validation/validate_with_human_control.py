"""
Validate LLM query variants against a HUMAN-VARIANT CONTROL.

Design: the same judge, same prompt, same scoring is applied to
  (a) human-written reformulations (CODEC variants_human) -- the ceiling
  (b) LLM-generated variants (GPT-4o, Qwen)
The headline measure is LLM performance RELATIVE to the human ceiling,
which removes the absolute-scale artifact of scoring short queries
against long multi-facet TREC narratives.

Fixes vs. the first pass:
  - retries on parse/API failure instead of scoring them 0
  - failures are excluded from stats, not counted as drift
  - facet-aware rubric: a variant may target one facet of a multi-facet
    narrative and still serve the information need

Usage:
    python validate_with_human_control.py --per_arm 100
"""
import asyncio
import json
import os
import random
import re
from argparse import ArgumentParser
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

parser = ArgumentParser()
parser.add_argument('--variant_dir', type=str, default='codec/queries')
parser.add_argument('--llm_sources', nargs='+', default=['variants_big', 'variants_qwen_big'])
parser.add_argument('--human_source', type=str, default='variants_human')
parser.add_argument('--per_arm', type=int, default=100)
parser.add_argument('--model', type=str, default='claude-opus-5')
parser.add_argument('--output_dir', type=str, default='validation/results')
parser.add_argument('--concurrency', type=int, default=8)
parser.add_argument('--seed', type=int, default=42)
args = parser.parse_args()

OUTPUT_DIR = Path(args.output_dir)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Identical prompt for both arms. Facet-aware: CODEC narratives are
# multi-paragraph and enumerate several sub-questions; a single query
# serves the need if it targets the need or a genuine facet of it.
JUDGE_PROMPT = """You are assessing whether a search query serves a documented information need.

The information need below is a TREC-style narrative. It is long and may enumerate
several facets or sub-questions. A real user with this need would issue SHORT queries,
each typically targeting the need as a whole OR one genuine facet of it. Judge the query
on whether it serves the need in that realistic sense -- not on whether it restates the
entire narrative.

INFORMATION NEED:
{description}

QUERY:
{variant}

Score 0-100 on how well this query serves that information need:
- 85-100: targets the need directly, or a central facet of it; a user with this need
          would plausibly issue this query and be well served by its results
- 70-84:  targets a genuine facet of the need; results would substantially serve the user
- 55-69:  related to the need and partially serving it, but with a notable shift in
          scope or emphasis
- 35-54:  touches the subject area but targets something the narrative does not ask for
- 0-34:   does not serve this information need

Output ONLY valid JSON:
{{"score": <int 0-100>, "facet": "<which facet of the need this targets, or 'whole need'>",
 "rationale": "<one sentence>", "confidence": <int 0-100>}}"""


async def judge(client, description: str, variant: str, attempts: int = 4) -> dict | None:
    """Return a judgment, or None if it could not be obtained. Never fabricates a 0."""
    for attempt in range(attempts):
        try:
            resp = await client.messages.create(
                model=args.model,
                max_tokens=400,
                messages=[{'role': 'user', 'content': JUDGE_PROMPT.format(
                    description=description, variant=variant)}],
                system='You assess whether search queries serve documented information needs. Respond with valid JSON only.',
            )
            text = ''
            for block in resp.content:
                if hasattr(block, 'text'):
                    text = block.text
                    break
            m = re.search(r'\{.*\}', text, re.DOTALL)
            if m:
                out = json.loads(m.group())
                if isinstance(out.get('score'), (int, float)):
                    return out
        except Exception as e:
            if attempt == attempts - 1:
                print(f'    ! gave up after {attempts} attempts: {type(e).__name__}')
            else:
                await asyncio.sleep(2 ** attempt)
    return None


def collect(sources: list[str], descriptions: dict) -> list[dict]:
    base = Path(args.variant_dir)
    out = []
    for source in sources:
        d = base / source
        if not d.exists():
            print(f'  ! {d} not found, skipping')
            continue
        for f in sorted(d.glob('*.json')):
            data = json.loads(f.read_text(encoding='utf-8'))
            topic = data['topic_id']
            desc = data.get('description') or descriptions.get(topic)
            if not desc:
                continue
            seen = set()
            for q in data['queries']:
                q = q.strip().strip('"')
                if not q or q.lower() in seen:
                    continue
                seen.add(q.lower())
                out.append({'topic_id': topic, 'variant': q,
                            'description': desc, 'source': source})
    return out


async def run_arm(client, name: str, items: list[dict]) -> list[dict]:
    print(f'\n=== {name}: {len(items)} queries ===')
    sem = asyncio.Semaphore(args.concurrency)
    done = {'n': 0}

    async def one(it):
        async with sem:
            j = await judge(client, it['description'], it['variant'])
            done['n'] += 1
            if done['n'] % 20 == 0:
                print(f'    {done["n"]}/{len(items)}')
            return {**it, 'arm': name, 'judgment': j}

    return await asyncio.gather(*[one(i) for i in items])


def stats(rows: list[dict]) -> dict:
    ok = [r for r in rows if r['judgment'] is not None]
    scores = [r['judgment']['score'] for r in ok]
    if not scores:
        return {'n': 0}
    scores_sorted = sorted(scores)
    return {
        'n_attempted': len(rows),
        'n_scored': len(ok),
        'n_unresolved': len(rows) - len(ok),
        'serves_need_rate_70': round(sum(1 for s in scores if s >= 70) / len(scores) * 100, 1),
        'serves_need_rate_55': round(sum(1 for s in scores if s >= 55) / len(scores) * 100, 1),
        'mean': round(sum(scores) / len(scores), 1),
        'median': scores_sorted[len(scores_sorted) // 2],
        'min': min(scores),
        'max': max(scores),
    }


async def main():
    from anthropic import AsyncAnthropic
    client = AsyncAnthropic(api_key=os.environ.get('ANTHROPIC_API_KEY'))

    descriptions = {x['number']: x['description']
                    for x in json.load(open(Path(args.variant_dir) / 'descriptions.json'))}

    human_pool = collect([args.human_source], descriptions)
    llm_pool = collect(args.llm_sources, descriptions)
    print(f'Pools -- human: {len(human_pool)}, llm: {len(llm_pool)}')

    random.seed(args.seed)
    human = random.sample(human_pool, min(args.per_arm, len(human_pool)))
    llm = random.sample(llm_pool, min(args.per_arm, len(llm_pool)))

    human_rows = await run_arm(client, 'human', human)
    llm_rows = await run_arm(client, 'llm', llm)

    all_rows = human_rows + llm_rows
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    (OUTPUT_DIR / f'judgments_{ts}.json').write_text(
        json.dumps(all_rows, indent=2, ensure_ascii=False), encoding='utf-8')

    h, l = stats(human_rows), stats(llm_rows)
    by_source = {}
    for s in args.llm_sources:
        by_source[s] = stats([r for r in llm_rows if r['source'] == s])

    summary = {
        'timestamp': ts, 'judge': args.model,
        'human_control': h, 'llm_variants': l, 'llm_by_source': by_source,
        'llm_relative_to_human_ceiling_pct': round(l['mean'] / h['mean'] * 100, 1) if h.get('mean') else None,
    }
    (OUTPUT_DIR / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')

    print('\n' + '=' * 62)
    print(f'{"":26s}{"HUMAN":>10s}{"LLM":>10s}')
    print('-' * 62)
    print(f'{"scored / attempted":26s}{h["n_scored"]:>4d}/{h["n_attempted"]:<5d}{l["n_scored"]:>5d}/{l["n_attempted"]:<5d}')
    print(f'{"serves need (>=70)":26s}{h["serves_need_rate_70"]:>9.1f}%{l["serves_need_rate_70"]:>9.1f}%')
    print(f'{"serves need (>=55)":26s}{h["serves_need_rate_55"]:>9.1f}%{l["serves_need_rate_55"]:>9.1f}%')
    print(f'{"mean score":26s}{h["mean"]:>10.1f}{l["mean"]:>10.1f}')
    print(f'{"median score":26s}{h["median"]:>10d}{l["median"]:>10d}')
    print('=' * 62)
    print(f'LLM mean as % of human ceiling: {summary["llm_relative_to_human_ceiling_pct"]}%')
    for s, st in by_source.items():
        if st.get('n'): continue
        print(f'  {s:24s} mean {st["mean"]:.1f}  >=70: {st["serves_need_rate_70"]:.1f}%')
    print(f'\nSaved -> {OUTPUT_DIR}/summary.json')


if __name__ == '__main__':
    asyncio.run(main())
