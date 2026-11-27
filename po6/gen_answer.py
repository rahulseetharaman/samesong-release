import asyncio
import json
from argparse import ArgumentParser
from pathlib import Path

import aiofiles
from openai_cost_calculator import estimate_cost

from constant import get_async_client, strip_thinking

PROMPT_TEMPLATE = Path('prompts/answer_prompt.txt').read_text(encoding='utf-8')

PARSER = ArgumentParser()
PARSER.add_argument('--input_file', type=str)
PARSER.add_argument('--output_dir', type=str)
PARSER.add_argument('--model_name', type=str)
PARSER.add_argument('--batch_size', type=int, default=0, help='Max concurrent requests (0 = unlimited)')
PARSER.add_argument('--batch_delay', type=float, default=0.0, help='Seconds to wait between batches')
ARGS = PARSER.parse_args()
CLIENT = get_async_client(ARGS.model_name)

Path(ARGS.output_dir).mkdir(parents=True, exist_ok=True)


def parse_queries(data) -> dict[int, list[dict]]:
  items = data if isinstance(data, list) else [data]
  groups: dict[int, list[dict]] = {}
  for item in items:
    pairs = [{'id': item['id'], 'pair': {'number': i + 1, 'query': q}} for i, q in enumerate(item['queries'])]
    groups.setdefault(item['id'], []).extend(pairs)
  return groups


async def gen_answers(payload: dict, model_name: str) -> dict:
  response = await CLIENT.chat.completions.create(
    model=model_name,
    messages=[{'role': 'user', 'content': PROMPT_TEMPLATE.format(query=payload['pair']['query'])}],
    temperature=0,
    max_tokens=16384,
    stop=['</s>', '<|endoftext|>'],
  )
  try:
    estimated_cost = estimate_cost(response)
  except Exception:
    estimated_cost = 0

  usage = response.usage
  return {
    'number': payload['pair']['number'],
    'model': model_name,
    'estimated_cost': estimated_cost,
    'tokens_used': [
      {
        'total_token': usage.total_tokens,
        'prompt_token': usage.prompt_tokens,
        'generated_token': usage.completion_tokens,
      }
    ]
    if usage
    else 0,
    'pair': {
      'query': payload['pair']['query'],
      'answer': strip_thinking(response.choices[0].message.content or ''),
    },
  }


async def process(pairs: list[dict]) -> None:
  out_file = Path(ARGS.output_dir) / f'set_{pairs[0]["id"]}.json'
  try:
    existing = json.loads(out_file.read_text(encoding='utf-8'))
  except (FileNotFoundError, json.JSONDecodeError):
    existing = []

  block = next((item for item in existing if item.get('id') == pairs[0]['id']), None)
  if not block:
    block = {'id': pairs[0]['id'], 'set': []}
    existing.append(block)

  done = {item['number'] for item in block['set']}
  print(f'Processing set {block["id"]}, {len(done)}/{len(pairs)} done.')
  todo = [pair for pair in pairs if pair['pair']['number'] not in done]
  print(f'{len(todo)} items to process.')
  if todo:
    batch_size = ARGS.batch_size or len(todo)
    for i in range(0, len(todo), batch_size):
      chunk = todo[i:i + batch_size]
      block['set'].extend(await asyncio.gather(*(gen_answers(pair, ARGS.model_name) for pair in chunk)))
      if ARGS.batch_delay > 0 and i + batch_size < len(todo):
        print(f'Batch done. Waiting {ARGS.batch_delay}s...')
        await asyncio.sleep(ARGS.batch_delay)

  block['set'].sort(key=lambda item: item['number'])
  existing.sort(key=lambda item: item['id'])

  async with aiofiles.open(out_file, 'w', encoding='utf-8') as f:
    await f.write(json.dumps(existing, indent=2))


def load_input(path: str) -> list[dict]:
  p = Path(path)
  if p.is_dir():
    files = sorted(p.rglob('queries_*.json'))
    return [json.loads(f.read_text(encoding='utf-8')) for f in files]
  return json.loads(p.read_text(encoding='utf-8'))


if __name__ == '__main__':
  groups = parse_queries(load_input(ARGS.input_file))

  async def run():
    for pairs in groups.values():
      if pairs:
        await process(pairs)

  asyncio.run(run())
