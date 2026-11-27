import json
import os
import re
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter, sleep
from typing import Any

from dotenv import load_dotenv

load_dotenv()

parser = ArgumentParser(description='Retrieve and Generate using RAG')
parser.add_argument('--input_path', type=str, required=True, help='Path to the input request file')
parser.add_argument('--model', type=str, default='gemma3:latest', help='Model to use for generation')
parser.add_argument('--output_dir', type=str, required=True, help='Path to save the output responses')
parser.add_argument('--max_output_tokens', type=int, default=16384, help='Maximum number of output tokens')
parser.add_argument('--rank', type=int, default=2, help='Number of top candidates to consider for generation')
parser.add_argument('--batch_size', type=int, default=0, help='Max requests per batch (0 = unlimited)')
parser.add_argument('--batch_delay', type=float, default=0.0, help='Seconds to wait between batches')
parser.add_argument('--no-think', action='store_true', dest='no_think', help='Disable Qwen3 thinking mode (prepend /no_think)')
args = parser.parse_args()

if args.model.startswith('gemini-'):
    os.environ.setdefault('OPENAI_BASE_URL', 'https://generativelanguage.googleapis.com/v1beta/openai/')
    if 'GOOGLE_API_KEY' in os.environ:
        os.environ.setdefault('OPENAI_API_KEY', os.environ['GOOGLE_API_KEY'])
elif any(args.model.startswith(p) for p in ('qwen', 'hoangquan456/', 'glm', 'llama')):
    os.environ.setdefault('OPENAI_BASE_URL', os.environ.get('OLLAMA_BASE_URL', 'http://localhost:11434/v1'))
    os.environ.setdefault('OPENAI_API_KEY', 'ollama')

import sys
sys.path.insert(0, str(Path(__file__).parent.parent / 'po6'))
from constant import resolve_model_name

from ragnaroc.retrieve_and_generate import retrieve_and_generate

input_path = Path(args.input_path)
output_dir = Path(args.output_dir) / Path(args.model.replace(':', '_'))
relative_parts = input_path.parts[1:] if len(input_path.parts) > 1 else input_path.parts
relative_path = Path(*relative_parts)
output_path = output_dir / relative_path.with_suffix('.json')
Path(output_path).parent.mkdir(parents=True, exist_ok=True)

if __name__ == '__main__':
  with Path(args.input_path).open() as f:
    requests_payload = json.load(f)
    requests_iter = list(requests_payload)
  print(f'Loaded {len(requests_iter)} requests from {args.input_path}')
  responses: list[dict[str, Any]] = []
  start = perf_counter()
  print(f'Starting processing {len(requests_iter)} requests...')
  todo = []
  for req in requests_iter:
    if output_path.exists():
      print(f'Skipping existing output for request: {req.get("query", {}).get("qid", "<no-qid>")}')
      with output_path.open() as out_f:
        responses.append(json.load(out_f))
      continue
    todo.append(req)
  batch_size = args.batch_size or len(todo) or 1
  for i in range(0, len(todo), batch_size):
    chunk = todo[i:i + batch_size]
    for req in chunk:
      print(f'Processing request: {req.get("query", {}).get("qid", "<no-qid>")}')
      response = retrieve_and_generate(
        request=req, max_output_tokens=args.max_output_tokens, model=resolve_model_name(args.model), rank=args.rank,
        no_think=args.no_think,
      )
      if response.get('answer'):
        response['answer'] = re.sub(r'<think>.*?</think>\s*', '', response['answer'], flags=re.DOTALL).strip()
      responses.append(response)
    if args.batch_delay > 0 and i + batch_size < len(todo):
      print(f'Batch done. Waiting {args.batch_delay}s...')
      sleep(args.batch_delay)
  end = perf_counter()
  print(f'Total time for {len(requests_iter)} requests: {end - start:.2f} seconds')
  with output_path.open('w') as out_f:
    if len(responses) == 1:
      json.dump(responses[0], out_f, indent=2)
    else:
      json.dump(responses, out_f, indent=2)
