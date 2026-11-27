import collections
import os
import time
from argparse import ArgumentParser
from collections.abc import Iterable
from pathlib import Path

import tiktoken
import json
from openai import OpenAI
from nuggetizer.core.types import ScoredNugget
from nuggetizer.models.nuggetizer import Nuggetizer

from _lenient_parse import patch_nuggetizer_parsing

patch_nuggetizer_parsing()

def load_env_file(env_path: Path) -> dict:
  env_vars = {}
  if env_path.exists():
    with env_path.open('r', encoding='utf-8') as f:
      for line in f:
        cleaned = line.strip()
        if not cleaned or cleaned.startswith('#'):
          continue
        cleaned = cleaned.removeprefix('export ')
        if '=' in cleaned:
          key, val = cleaned.split('=', 1)
          env_vars[key] = val.strip().strip('"').strip("'")
  return env_vars

env_local_path = Path(__file__).resolve().parent.parent / '.env.local'
env_file = Path(__file__).resolve().parent.parent / '.env'
env_vars = {}
if env_local_path.exists():
  env_vars.update(load_env_file(env_local_path))
if env_file.exists():
  env_vars.update(load_env_file(env_file))

parser = ArgumentParser()
parser.add_argument('--model', type=str, default='gemma3:4b', help='Ollama model for nugget assignment')
parser.add_argument('--input_nuggets', type=str, help='Path to the input nuggets JSON file')
parser.add_argument('--input_candidates', type=str, help='Path to the input candidates JSON file')
parser.add_argument('--token_limit', type=int, default=512, help='Token limit for context truncation')
parser.add_argument('--output_dir', type=str, help='Directory to the output JSON file')
parser.add_argument('--batch_size', type=int, default=0, help='Max requests per batch (0 = unlimited)')
parser.add_argument('--batch_delay', type=float, default=0.0, help='Seconds to wait between batches')
parser.add_argument('--force', action='store_true', help='Re-run all assignments even if already done')
args = parser.parse_args()

Path(args.output_dir).mkdir(parents=True, exist_ok=True)
with Path(args.input_nuggets).open('r', encoding='utf-8') as f:
  nuggets = json.load(f)
with Path(args.input_candidates).open('r', encoding='utf-8') as f:
  candidates = json.load(f)

print(f"Model: {args.model}")
client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")


def truncate_to_tokens(text: str, token_limit: int) -> str:
  ENCODER = tiktoken.get_encoding('o200k_base')
  tokens = ENCODER.encode(text)
  if len(tokens) <= token_limit:
    print(f'Text within token limit: {len(tokens)} < {token_limit}')
    return text
  out = ENCODER.decode(tokens[:token_limit])
  print(f'Truncated text to {token_limit} as the original text has {len(tokens)} > {token_limit}')
  return out


def assign_nuggets_with_deepseek(client, model: str, query: str, context: str, nuggets: list[dict]) -> list[dict]:
  """Use local Ollama model to assign nuggets to retrieved context."""
  nugget_texts = '\n'.join([f"{i+1}. {n['text']}" for i, n in enumerate(nuggets)])

  prompt = f"""Classify each nugget as:
support = directly supported by the context
partial_support = partially supported
not_support = not supported

Query: {query}

Context:
{context}

Nuggets:
{nugget_texts}

For each nugget, output ONLY one word on each line: support, partial_support, or not_support"""

  response = client.chat.completions.create(
    model=model,
    messages=[{"role": "user", "content": prompt}],
  )

  text = response.choices[0].message.content.strip()
  lines = text.split('\n')

  # Extract assignments from response lines
  assignments = []
  for i, nugget in enumerate(nuggets):
    # Get the corresponding line, defaulting to not_support
    assignment = 'not_support'
    if i < len(lines):
      line = lines[i].strip().lower()
      if 'partial' in line:
        assignment = 'partial_support'
      elif 'support' in line:
        assignment = 'support'
    assignments.append({'text': nugget['text'], 'assignment': assignment})

  return assignments


def process_candidate(
  nugget_record: dict, query_text: str, candidate: dict, client, model: str, token_limit: int
) -> list[dict]:
  nuggets_data: Iterable[dict] = nugget_record.get('nuggets', [])
  context = candidate['doc'].get('segment', '')
  truncated_context = truncate_to_tokens(context, token_limit)
  ENCODER = tiktoken.get_encoding('o200k_base')
  tokens = ENCODER.encode(truncated_context)

  assigned_nuggets = assign_nuggets_with_deepseek(client, model, query_text, truncated_context, list(nuggets_data))

  output_record = {
    'qid': nugget_record['qid'],
    'query_text': query_text,
    'candidate_text': truncated_context,
    'candidate_tokens': len(tokens),
    'docid': candidate['docid'],
    'score': candidate.get('score'),
    'nuggets': assigned_nuggets,
  }

  assignment_stats = collections.Counter(n.get('assignment') for n in assigned_nuggets)
  print(assignment_stats)
  output_record['assignment_counts'] = {
    assignment: assignment_stats.get(assignment, 0) for assignment in ('support', 'partial_support', 'not_support')
  }

  return [output_record]


if __name__ == '__main__':
  all_tasks = []
  for nugget_record, candidate_record in zip(nuggets, candidates, strict=False):
    qid_dir = Path(args.output_dir) / f'QID_{nugget_record["qid"]}'
    qid_dir.mkdir(parents=True, exist_ok=True)
    query_text = candidate_record['query']['text']
    print(f'Collecting QID={nugget_record["qid"]} with {len(candidate_record["candidates"])} candidates')
    for candidate in candidate_record['candidates']:
      output_path = qid_dir / f'{candidate["docid"]}.json'
      if not args.force and output_path.exists():
        print(f'Skipping already processed candidate {candidate["docid"]}')
        continue
      all_tasks.append((nugget_record, query_text, candidate, qid_dir))

  batch_size = args.batch_size or len(all_tasks) or 1
  for i in range(0, len(all_tasks), batch_size):
    chunk = all_tasks[i:i + batch_size]
    for nugget_record, query_text, candidate, qid_dir in chunk:
      output_path = qid_dir / f'{candidate["docid"]}.json'
      output_record = process_candidate(nugget_record, query_text, candidate, client, args.model, args.token_limit)
      print(f'Finish output record number {candidate["docid"]}')
      with output_path.open('w', encoding='utf-8') as out_f:
        json.dump(output_record, out_f, ensure_ascii=False, indent=2)
    if args.batch_delay > 0 and i + batch_size < len(all_tasks):
      print(f'Batch done. Waiting {args.batch_delay}s...')
      time.sleep(args.batch_delay)
