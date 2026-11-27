
import asyncio
import json
import re
from argparse import ArgumentParser
from pathlib import Path

import aiofiles
from dotenv import load_dotenv
from openai_cost_calculator import estimate_cost

from constant import ASYNC_CLIENT, strip_thinking

load_dotenv()

PROMPT_TEMPLATE = Path('prompts/query_prompt.txt').read_text(encoding='utf-8')

PARSER = ArgumentParser()
PARSER.add_argument('--input_file', type=str)
PARSER.add_argument('--output_dir', type=str)
PARSER.add_argument('--model_name', type=str)
PARSER.add_argument('--batch_size', type=int, default=0, help='Max concurrent requests (0 = unlimited)')
PARSER.add_argument('--batch_delay', type=float, default=0.0, help='Seconds to wait between batches')
ARGS = PARSER.parse_args()

output_path = Path(ARGS.output_dir) / Path(ARGS.input_file).stem
output_path.mkdir(parents=True, exist_ok=True)


def _parse_queries(text: str) -> list[str]:
  queries = []
  for line in text.splitlines():
    line = line.strip()
    if not line:
      continue
    # strip numbering: "1. ", "1) ", "1 - ", etc.
    line = re.sub(r'^\d+[.)]\s*', '', line)
    line = re.sub(r'^\d+\s+-\s*', '', line)
    # strip bullet/dash prefixes: "- ", "* ", "• "
    line = re.sub(r'^[-*•]\s+', '', line).strip()
    # skip header/preamble lines (end with colon, or contain "here are" / "following")
    low = line.lower()
    if not line or line.endswith(':') or 'here are' in low or 'following' in low:
      continue
    queries.append(line)
  return queries


async def gen_queries(input: dict, model_name: str) -> None:
  response = await ASYNC_CLIENT.chat.completions.create(
    model=model_name,
    messages=[
      {
        'role': 'system',
        'content': 'You are a helpful assistant that generates diverse search queries based on information needs.',
      },
      {'role': 'user', 'content': PROMPT_TEMPLATE.format(description=input['description'])},
    ],
    max_tokens=2048,
    temperature=0.7,
  )
  res = strip_thinking(response.choices[0].message.content or '')
  queries = _parse_queries(res)
  estimated_cost = 0
  try:
    estimated_cost = estimate_cost(response)
  except Exception:
    pass

  out = {
    'id': input['number'],
    'queries': queries,
    'description': input['description'],
    'model': model_name,
    'estimated_cost': estimated_cost,
    'tokens_used': [
      {
        'total_token': response.usage.total_tokens,
        'prompt_token': response.usage.prompt_tokens,
        'generated_token': response.usage.completion_tokens,
      }
    ]
    if response.usage
    else 0,
    'generated_at': response.created,
  }
  print(f'Generated queries for description {input["number"]}')
  async with aiofiles.open(output_path / f'queries_{input["number"]}.json', 'w', encoding='utf-8') as f:
    await f.write(json.dumps(out, indent=2))


async def run(input: list[dict]):
  batch_size = ARGS.batch_size or len(input)
  for i in range(0, len(input), batch_size):
    chunk = input[i:i + batch_size]
    await asyncio.gather(*[gen_queries(item, ARGS.model_name) for item in chunk])
    if ARGS.batch_delay > 0 and i + batch_size < len(input):
      print(f'Batch done. Waiting {ARGS.batch_delay}s before next batch...')
      await asyncio.sleep(ARGS.batch_delay)


if __name__ == '__main__':
  generated = {int(p.stem.split('_')[-1].split('.')[0]) for p in output_path.glob('queries_*.json')}
  input_data = json.loads(Path(ARGS.input_file).read_text(encoding='utf-8'))
  remaining_prompts = [d for d in input_data if d['number'] not in generated]
  if len(remaining_prompts) < len(input_data):
    print(f'Skipping {len(input_data) - len(remaining_prompts)} already generated prompts.')
  asyncio.run(run(remaining_prompts))
