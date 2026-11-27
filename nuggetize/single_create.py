import json
import os
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter, sleep
from types import SimpleNamespace

import tiktoken
from dotenv import load_dotenv
from nuggetizer.core.types import Document, Query, Request
from nuggetizer.models.nuggetizer import Nuggetizer
from openai_cost_calculator import estimate_cost

from _lenient_parse import patch_nuggetizer_parsing

patch_nuggetizer_parsing()
load_dotenv()
parser = ArgumentParser()
parser.add_argument('--input', type=str, default='test.json', help='Path to the input JSON file')
parser.add_argument('--output', type=str, help='Path to the output directory')
parser.add_argument('--model', type=str, default='glm4:32b', help='Model name for nugget creation')
parser.add_argument('--batch_size', type=int, default=0, help='Max requests per batch (0 = unlimited)')
parser.add_argument('--batch_delay', type=float, default=0.0, help='Seconds to wait between batches')
args = parser.parse_args()

INPUT_PATH = Path(args.input)
OUTPUT_DIR = Path(args.output)
MODEL_NAME = args.model

RUN_FOLDER = INPUT_PATH.parent.name
RUN_NAME = INPUT_PATH.stem
NUGGETIZER = Nuggetizer(model=MODEL_NAME)
ENCODING = tiktoken.get_encoding('cl100k_base')


def build_usage(prompt_tokens: int = 0, completion_tokens: int = 0) -> SimpleNamespace:
  return SimpleNamespace(
    prompt_tokens=prompt_tokens,
    completion_tokens=completion_tokens,
    prompt_tokens_details=SimpleNamespace(cached_tokens=0),
  )


def calculate_prompt_cost(tokens: int) -> float:
  response = SimpleNamespace(model=MODEL_NAME, usage=build_usage(prompt_tokens=tokens))
  try:
    cost = estimate_cost(response)
    return float(cost['prompt_cost_uncached'])
  except:
    return 0.0


def calculate_completion_cost(tokens: int) -> float:
  response = SimpleNamespace(model=MODEL_NAME, usage=build_usage(completion_tokens=tokens))
  try:
    cost = estimate_cost(response)
    return float(cost['completion_cost'])
  except:
    return 0.0


def create_cost_report(request: Request, nuggets: dict) -> dict:
  loaded_tokens = sum(len(ENCODING.encode(document.segment)) for document in request.documents)
  output_text = json.dumps(nuggets['nuggets'], ensure_ascii=False)
  output_tokens = len(ENCODING.encode(output_text))
  input_cost = calculate_prompt_cost(loaded_tokens)
  output_cost = calculate_completion_cost(output_tokens)
  return {
    'token_loaded_from_query': loaded_tokens,
    'token_output': output_tokens,
    'cost_input_tokens': input_cost,
    'cost_output_tokens': output_cost,
  }


def load_request_with_one_candidate(data: list[dict], candidate_order: int, qid: str | None = None) -> list[Request]:
  request: list[Request] = []
  for item in data:
    if qid is not None and item.get('query', {}).get('qid') != qid:
      continue
    query = Query(qid=item['query']['qid'], text=item['query']['text'])
    candidates = item.get('candidates', [])
    if not candidates:
      continue
    if candidate_order >= len(candidates):
      return request
    candidate = candidates[candidate_order]
    segment = candidate.get('doc', {}).get('segment', '')
    document = Document(docid=candidate['docid'], segment=segment)
    tokens_count = len(ENCODING.encode(document.segment))
    input_cost = calculate_prompt_cost(tokens_count)
    print(f'Input cost for docid {document.docid}: ${input_cost:.6f}')
    print(f'Loaded query {query.qid} with candidate {candidate_order} - docid {document.docid} ({tokens_count} tokens)')
    request.append(Request(query=query, documents=[document]))
  if qid is not None and not request:
    raise ValueError(f'No entries found for qid {qid}')
  return request


def create_nuggets(request: Request) -> dict:
  query_text = request.query.text
  query_id = request.query.qid
  scored_nuggets = NUGGETIZER.create(request)
  out = {
    'query': query_text,
    'qid': query_id,
    'nuggets': [{'text': nugget.text, 'importance': nugget.importance} for nugget in scored_nuggets],
  }
  output_text = json.dumps(out['nuggets'], ensure_ascii=False)
  output_tokens = len(ENCODING.encode(output_text))
  out_cost = calculate_completion_cost(output_tokens)
  print(f'Output cost for {len(scored_nuggets)} nuggets: ${out_cost:.6f}')
  print(f'Created {len(scored_nuggets)} nuggets for query {query_id}')
  return out


if __name__ == '__main__':
  base_output = OUTPUT_DIR / RUN_FOLDER / RUN_NAME
  base_output.mkdir(parents=True, exist_ok=True)
  with INPUT_PATH.open('r', encoding='utf-8') as source:
    data = json.load(source)
  all_tasks = []
  for qid in sorted({item['query']['qid'] for item in data}):
    output_dir = base_output / f'QID_{qid}'
    cost_output_dir = Path('logging') / MODEL_NAME / RUN_FOLDER / RUN_NAME / f'QID_{qid}'
    output_dir.mkdir(parents=True, exist_ok=True)
    cost_output_dir.mkdir(parents=True, exist_ok=True)
    processed = {p.stem for p in output_dir.glob('*.json')}
    for candidate_order in range(10):
      if str(candidate_order) in processed:
        print(f'Skipping candidate {candidate_order} for QID {qid}: already processed.')
        continue
      all_tasks.append((qid, candidate_order, output_dir, cost_output_dir))

  batch_size = args.batch_size or len(all_tasks) or 1
  for i in range(0, len(all_tasks), batch_size):
    chunk = all_tasks[i:i + batch_size]
    for qid, candidate_order, output_dir, cost_output_dir in chunk:
      print(f'Processing QID: {qid}, candidate: {candidate_order}')
      start = perf_counter()
      requests = load_request_with_one_candidate(data, candidate_order, qid)
      for req in requests:
        nuggets = create_nuggets(req)
        with Path(output_dir / f'{candidate_order}.json').open('w', encoding='utf-8') as f:
          json.dump(nuggets, f, ensure_ascii=False, indent=2)
        cost_report = create_cost_report(req, nuggets)
        with Path(cost_output_dir / f'{candidate_order}.json').open('w', encoding='utf-8') as f:
          json.dump(cost_report, f, ensure_ascii=False, indent=2)
      end = perf_counter()
      print(f'Processed candidate {candidate_order} for query {qid} in {end - start:.2f} seconds')
    if args.batch_delay > 0 and i + batch_size < len(all_tasks):
      print(f'Batch done. Waiting {args.batch_delay}s...')
      sleep(args.batch_delay)
