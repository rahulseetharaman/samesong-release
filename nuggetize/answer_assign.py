import json
import time
import os
from argparse import ArgumentParser
from pathlib import Path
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
parser.add_argument('--input_path', type=str)
parser.add_argument('--nuggets', type=str)
parser.add_argument('--output_dir', type=str)
parser.add_argument('--model', type=str, default='gemma3:4b', help='Ollama model for nugget assignment')
parser.add_argument('--batch_size', type=int, default=0, help='Max requests per batch (0 = unlimited)')
parser.add_argument('--batch_delay', type=float, default=0.0, help='Seconds to wait between batches')
parser.add_argument('--force', action='store_true', help='Re-run all assignments even if already done')
args = parser.parse_args()
input_path = Path(args.input_path)
output_root = Path(args.output_dir)

relative_parts = None
for idx, part in enumerate(input_path.parts):
  if part.endswith('records'):
    relative_parts = input_path.parts[idx + 1 :]
    break

if relative_parts is None:
  relative_parts = input_path.parts[-1:]

subdir_parts = relative_parts[:-1]
target_name = Path(relative_parts[-1]).stem
if 'record' in target_name:
  target_name = target_name.replace('record', 'assigned', 1)
else:
  target_name = f'assigned_{target_name}'
output_filename = f'{target_name}.json'
output_path = output_root.joinpath(*subdir_parts, output_filename) if subdir_parts else output_root / output_filename
output_path.parent.mkdir(parents=True, exist_ok=True)


def load_answer_records(path: Path) -> list[dict]:
  records = json.load(path.open(encoding='utf-8'))
  if not records:
    return records

  first = records[0]

  # Handle deeply nested list format (RAG): [[[[{query, answer, ...}]]]], ...
  if isinstance(first, list):
    normalized = []

    def flatten_and_extract(obj):
      """Recursively flatten nested lists and extract dicts"""
      if isinstance(obj, dict):
        if 'query' in obj or 'answer' in obj:
          answer = obj.get('answer', '')
          query_text = obj.get('query', '')
          if isinstance(query_text, dict):
            query_text = query_text.get('text', query_text.get('qid', ''))
          qid = obj.get('qid')
          if isinstance(obj.get('query'), dict):
            qid = obj['query'].get('qid', qid)
          normalized.append({
            'qid': qid,
            'query': query_text,
            'answer_text': answer,
            'response_length': len(answer),
          })
      elif isinstance(obj, list):
        for item in obj:
          flatten_and_extract(item)

    for item in records:
      flatten_and_extract(item)

    return normalized if normalized else records

  # Set-based format from gen_answer.py: [{id, set: [{pair: {query, answer}}]}]
  if isinstance(first, dict) and 'answer' not in first and 'set' in first:
    normalized = []
    for entry in records:
      set_id = entry.get('id')
      for item in entry.get('set', []):
        pair = item.get('pair', {})
        answer = pair.get('answer', '')
        normalized.append({
          'set': set_id,
          'qid': item.get('number'),
          'query': pair.get('query'),
          'answer_text': answer,
          'response_length': len(answer),
        })
    return normalized

  # RAG / gen / retrieval-only format: [{query: {qid, text}, answer, ...}]
  if isinstance(first, dict) and isinstance(first.get('query'), dict):
    normalized = []
    for rec in records:
      answer = rec.get('answer', '')
      normalized.append({
        'qid': rec['query'].get('qid'),
        'query': rec['query'].get('text'),
        'answer_text': answer,
        'response_length': len(answer),
      })
    return normalized

  # Flat format with 'answer' instead of 'answer_text'
  if isinstance(first, dict) and 'answer_text' not in first and 'answer' in first:
    for rec in records:
      rec['answer_text'] = rec.pop('answer')
      rec.setdefault('response_length', len(rec['answer_text']))

  return records


def assign_nuggets_with_deepseek(client, model: str, query: str, answer: str, nuggets: list[dict]) -> list[dict]:
  """Use local Ollama model to assign nuggets to answer."""
  nugget_texts = '\n'.join([f"{i+1}. {n['text']}" for i, n in enumerate(nuggets)])

  prompt = f"""Classify each nugget as:
support = directly supported by the answer
partial_support = partially supported
not_support = not supported

Query: {query}

Answer: {answer}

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
      elif 'not' in line:
        assignment = 'not_support'
      elif 'support' in line:
        assignment = 'support'
    assignments.append({'text': nugget['text'], 'assignment': assignment})

  return assignments


def process_record(
  answer_record: dict,
  nugget_record: dict,
  client,
  model: str,
) -> dict:
  """Return records from answer and nugget files to create output record."""
  answer_text = answer_record['answer_text']
  nuggets = nugget_record['nuggets']
  query = nugget_record.get('query', 'N/A')
  qid = nugget_record['qid']
  print('processing qid:', qid)

  assigned_nuggets = assign_nuggets_with_claude(client, model, query, answer_text, nuggets)

  output_record = {
    'query': nugget_record['query'],
    'qid': qid,
    'answer_text': answer_text,
    'response_length': answer_record['response_length'],
    'nuggets': assigned_nuggets,
  }

  assignment_stats = {
    assignment: sum(1 for n in assigned_nuggets if n.get('assignment') == assignment)
    for assignment in ['support', 'partial_support', 'not_support']
  }
  print('assignment stats:', assignment_stats)

  return output_record


def process_records(
  answer_records: list[dict],
  nugget_records: list[dict],
  client,
  model: str,
  batch_size: int = 0,
  batch_delay: float = 0.0,
  force: bool = False,
) -> list[dict]:
  output_records = []
  nugget_records_by_qid = {str(n['qid']): n for n in nugget_records}
  effective_batch = batch_size or len(answer_records) or 1

  for i in range(0, len(answer_records), effective_batch):
    batch = answer_records[i:i + effective_batch]
    for answer_record in batch:
      qid = str(answer_record['qid'])
      print('processing answer qid:', qid)
      nugget_record = nugget_records_by_qid.get(qid)
      if nugget_record is None:
        raise ValueError(f'No nugget record found for qid={qid}')
      assigned_nuggets = assign_nuggets_with_deepseek(client, model, nugget_record.get('query', 'N/A'), answer_record['answer_text'], nugget_record['nuggets'])

      output_record = {
        'query': nugget_record['query'],
        'qid': answer_record['qid'],
        'answer_text': answer_record['answer_text'],
        'response_length': answer_record['response_length'],
        'nuggets': assigned_nuggets,
      }

      assignment_stats = {
        assignment: sum(1 for n in assigned_nuggets if n.get('assignment') == assignment)
        for assignment in ['support', 'partial_support', 'not_support']
      }
      print('assignment stats:', assignment_stats)
      output_records.append(output_record)
    if batch_delay > 0 and i + effective_batch < len(answer_records):
      print(f'Batch done. Waiting {batch_delay}s...')
      time.sleep(batch_delay)
  return output_records


if __name__ == '__main__':
  print(f"Model: {args.model}")
  ollama_host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
  client = OpenAI(base_url=f"{ollama_host}/v1", api_key="ollama", timeout=1800)

  answer_records = load_answer_records(input_path)
  nugget_records = json.load(Path(args.nuggets).open(encoding='utf-8'))

  output_records = process_records(
    answer_records=answer_records,
    nugget_records=nugget_records,
    client=client,
    model=args.model,
    batch_size=args.batch_size,
    batch_delay=args.batch_delay,
    force=args.force,
  )

  with output_path.open('w', encoding='utf-8') as f:
    json.dump(output_records, f, indent=2)
