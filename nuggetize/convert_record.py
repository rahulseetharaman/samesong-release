import json
from argparse import ArgumentParser
from pathlib import Path

parser = ArgumentParser()
parser.add_argument('input_path', type=str)
parser.add_argument('output_dir', type=str, default='data/records/')
parser.add_argument('format', type=str, choices=['gen', 'rag'], default='gen')
args = parser.parse_args()

input_path = args.input_path
output_dir = args.output_dir
format = args.format
input_path_obj = Path(input_path)


def gen_records(input_path: str) -> list:
  data = json.loads(Path(input_path).read_text(encoding='utf-8'))
  records = []
  for each in data[0]['set']:
    out = {
      'set': data[0]['id'],
      'qid': each['number'],
      'query': each['pair']['query'],
      'answer': each['pair']['answer'],
      'response_length': len(each['pair']['answer']),
    }
    records.append(out)
  return records


def rag_records(input_path: str) -> list:
  records = []
  with Path(input_path).open('r', encoding='utf-8') as f:
    input_data = json.load(f)
  if isinstance(input_data, dict):
    items = [input_data]
  elif isinstance(input_data, list):
    items = []
    for item in input_data:
      if isinstance(item, list):
        items.extend(item)
      else:
        items.append(item)
  else:
    raise TypeError(f'Unsupported rag input type: {type(input_data).__name__}')
  for idx, data in enumerate(items):
    if not isinstance(data, dict):
      raise TypeError(f'Expected dict for record {idx}, got {type(data).__name__}')
    query_section = data.get('query') or {}
    pair_section = data.get('pair') or {}
    qid = None
    query_text = None
    rank = None
    if isinstance(query_section, dict):
      qid = query_section.get('qid')
      query_text = query_section.get('text')
      rank = query_section.get('rank')
    elif isinstance(query_section, str):
      query_text = query_section
    answer_text = None
    if isinstance(pair_section, dict):
      answer_text = pair_section.get('answer')
    elif isinstance(pair_section, str):
      answer_text = pair_section
    if query_text is None and isinstance(data.get('prompt'), str):
      query_text = data.get('prompt')
    if answer_text is None and isinstance(data.get('answer'), str):
      answer_text = data.get('answer')
    if qid is None:
      qid = idx + 1
    if query_text is None:
      query_text = ''
    if answer_text is None:
      answer_text = ''
    out = {
      'qid': qid,
      'query': query_text,
      'answer_text': answer_text,
      'rank': rank,
      'response_length': len(answer_text),
    }
    records.append(out)
  return records


if __name__ == '__main__':
  if format == 'gen':
    output_records = gen_records(input_path)
  elif format == 'rag':
    output_records = rag_records(input_path)
  else:
    raise ValueError(f'Unsupported format: {format}')

  mapped_output_path = None
  for source_prefix, target_prefix in (
    (Path('data') / 'raggen_qa_set', Path('data') / 'records' / 'rag'),
    (Path('data') / 'gen_qa_set', Path('data') / 'records' / 'gen'),
  ):
    try:
      relative_part = input_path_obj.relative_to(source_prefix)
      mapped_output_path = target_prefix / relative_part
      break
    except ValueError:
      continue

  if mapped_output_path is None:
    output_path = Path(output_dir) / input_path_obj.name.replace(input_path_obj.suffix, '.json')
  else:
    output_path = mapped_output_path

  output_path.parent.mkdir(parents=True, exist_ok=True)
  with output_path.open('w', encoding='utf-8') as f:
    json.dump(output_records, f, indent=2, ensure_ascii=False)
