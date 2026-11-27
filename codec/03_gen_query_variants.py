"""
Generate intent-preserving query variants for CODEC topics.
Wraps po6/gen_query.py logic but reads from CODEC descriptions.json.

Usage:
    python 03_gen_query_variants.py --model_name gpt-4o-mini --output_dir codec/queries/variants
"""
import asyncio
import json
from argparse import ArgumentParser
from pathlib import Path

import re

import aiofiles
from dotenv import load_dotenv

load_dotenv()

import sys
sys.path.insert(0, str(Path(__file__).parent.parent / 'po6'))
from constant import get_async_client, resolve_model_name, strip_thinking

PROMPT_TEMPLATE = Path(__file__).parent.parent / 'prompts' / 'query_prompt.txt'

parser = ArgumentParser()
parser.add_argument('--descriptions', type=str, default='codec/queries/descriptions.json')
parser.add_argument('--output_dir', type=str, default='codec/queries/variants')
parser.add_argument('--model_name', type=str, default='gpt-4o-mini')
parser.add_argument('--topic_id', type=str, default=None, help='Process single topic only')
parser.add_argument('--batch_size', type=int, default=0, help='Max concurrent requests (0 = unlimited)')
parser.add_argument('--batch_delay', type=float, default=0.0, help='Seconds to wait between batches')
parser.add_argument('--no-think', action='store_true', dest='no_think', help='Disable Qwen3 thinking mode (prepend /no_think)')
args = parser.parse_args()

OUTPUT_DIR = Path(args.output_dir)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PROMPT = PROMPT_TEMPLATE.read_text(encoding='utf-8')
CLIENT = get_async_client(args.model_name)


async def gen_variants(topic: dict) -> None:
    out_path = OUTPUT_DIR / f'{topic["number"]}.json'
    if out_path.exists():
        print(f'Skipping {topic["number"]}: already done')
        return

    response = await CLIENT.chat.completions.create(
        model=resolve_model_name(args.model_name),
        messages=[
            {
                'role': 'system',
                'content': 'You are a helpful assistant that generates diverse search queries based on information needs.',
            },
            {'role': 'user', 'content': ('/no_think\n' if args.no_think else '') + PROMPT.format(description=topic['description'])},
        ],
        max_tokens=2048,
        temperature=0.7,
    )
    text = strip_thinking(response.choices[0].message.content or '')
    queries = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        line = re.sub(r'^\d+[.)]\s*', '', line)
        line = re.sub(r'^\d+\s+-\s*', '', line)
        line = re.sub(r'^[-*•]\s+', '', line).strip()
        low = line.lower()
        if not line or line.endswith(':') or 'here are' in low or 'following' in low:
            continue
        queries.append(line)

    out = {
        'topic_id': topic['number'],
        'queries': queries,
        'description': topic['description'],
        'model': args.model_name,
    }
    async with aiofiles.open(out_path, 'w', encoding='utf-8') as f:
        await f.write(json.dumps(out, indent=2, ensure_ascii=False))
    print(f'{topic["number"]}: generated {len(queries)} variants')


async def run(topics: list[dict]) -> None:
    batch_size = args.batch_size or len(topics)
    for i in range(0, len(topics), batch_size):
        chunk = topics[i:i + batch_size]
        await asyncio.gather(*[gen_variants(t) for t in chunk])
        if args.batch_delay > 0 and i + batch_size < len(topics):
            print(f'Batch done. Waiting {args.batch_delay}s before next batch...')
            await asyncio.sleep(args.batch_delay)


if __name__ == '__main__':
    descriptions = json.loads(Path(args.descriptions).read_text(encoding='utf-8'))
    if args.topic_id:
        descriptions = [d for d in descriptions if d['number'] == args.topic_id]
    asyncio.run(run(descriptions))
