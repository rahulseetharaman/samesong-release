"""
Generate direct answers (no retrieval) for CODEC query variants.

For each topic, sends every query variant to the LLM and saves the answer.
Output format matches ragnaroc so answer_assign.py can consume it directly.

Usage:
    python codec/07_gen_answers.py \
      --variants_dir codec/queries/variants_big \
      --output_dir codec/gen/big_big \
      --model_name gpt-4o \
      --batch_size 25 --batch_delay 52
"""
import asyncio
import json
import sys
from argparse import ArgumentParser
from pathlib import Path

import aiofiles
from dotenv import load_dotenv

load_dotenv()

sys.path.insert(0, str(Path(__file__).parent.parent / 'po6'))
from constant import get_async_client, resolve_model_name, strip_thinking

PROMPT_TEMPLATE = (Path(__file__).parent.parent / 'prompts' / 'answer_prompt.txt').read_text(encoding='utf-8')

parser = ArgumentParser()
parser.add_argument('--variants_dir', type=str, required=True, help='Directory with variant files')
parser.add_argument('--output_dir', type=str, required=True, help='Output directory for answers')
parser.add_argument('--model_name', type=str, required=True, help='Model to generate answers')
parser.add_argument('--batch_size', type=int, default=0, help='Max concurrent requests (0 = unlimited)')
parser.add_argument('--batch_delay', type=float, default=0.0, help='Seconds to wait between batches')
parser.add_argument('--no-think', action='store_true', dest='no_think', help='Disable Qwen3 thinking mode (prepend /no_think)')
args = parser.parse_args()

OUTPUT_DIR = Path(args.output_dir)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CLIENT = get_async_client(args.model_name)


async def gen_answer(query: str, model: str) -> str:
    content = PROMPT_TEMPLATE.format(query=query)
    if args.no_think:
        content = '/no_think\n' + content
    response = await CLIENT.chat.completions.create(
        model=resolve_model_name(model),
        messages=[{'role': 'user', 'content': content}],
        temperature=0,
        max_tokens=16384,
    )
    return strip_thinking(response.choices[0].message.content or '')


async def process_topic(topic_id: str, queries: list[str]) -> None:
    out_path = OUTPUT_DIR / f'{topic_id}.json'
    if out_path.exists():
        print(f'Skipping {topic_id}: already done')
        return

    results = []
    batch_size = args.batch_size or len(queries)
    for i in range(0, len(queries), batch_size):
        chunk = queries[i:i + batch_size]
        answers = await asyncio.gather(*[gen_answer(q, args.model_name) for q in chunk])
        for q, a in zip(chunk, answers):
            results.append({
                'query': {'qid': topic_id, 'text': q},
                'answer': a,
                'model': args.model_name,
            })
        if args.batch_delay > 0 and i + batch_size < len(queries):
            print(f'  Batch done. Waiting {args.batch_delay}s...')
            await asyncio.sleep(args.batch_delay)

    async with aiofiles.open(out_path, 'w', encoding='utf-8') as f:
        await f.write(json.dumps(results, indent=2, ensure_ascii=False))
    print(f'{topic_id}: generated {len(results)} answers')


async def run() -> None:
    variants_dir = Path(args.variants_dir)
    for variant_file in sorted(variants_dir.glob('*.json')):
        topic_id = variant_file.stem
        data = json.loads(variant_file.read_text(encoding='utf-8'))
        queries = data.get('queries', [])
        if not queries:
            continue
        await process_topic(topic_id, queries)


if __name__ == '__main__':
    asyncio.run(run())
