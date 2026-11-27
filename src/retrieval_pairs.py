import json
from argparse import ArgumentParser
from pathlib import Path

import tiktoken

parser = ArgumentParser()
parser.add_argument('--input_file', type=str, required=True, help='Path to the input JSONL data file.')
parser.add_argument('--top_k', type=int, default=2, help='Number of top retrieval candidates to consider.')
parser.add_argument(
  '--max_output_tokens', type=int, default=512, help='Maximum number of tokens for the output segments.'
)
parser.add_argument('--output_dir', type=str, required=False, help='Directory to save the merged JSON file.')
parser.add_argument('--stored_dir', type=str, required=False, help='Directory to store intermediate files.')
args = parser.parse_args()
top_k = args.top_k
max_output_tokens = args.max_output_tokens
input_file = Path(args.input_file)
data = json.loads(input_file.read_text(encoding='utf-8'))

stored_dir = Path(args.stored_dir) if args.stored_dir else None
output_dir = Path(args.output_dir) if args.output_dir else None
if stored_dir is not None:
  stored_dir.mkdir(parents=True, exist_ok=True)
if output_dir is not None:
  output_dir.mkdir(parents=True, exist_ok=True)
  relative_parts = input_file.parts[1:] if len(input_file.parts) > 1 else input_file.parts
  relative_dirs = relative_parts[:-1]
  if relative_dirs:
    output_path = output_dir.joinpath(*relative_dirs, 'merge.json')
  else:
    output_path = output_dir / 'merge.json'
else:
  output_path = None


def truncate_to_tokens(text: str, token_limit: int) -> str:
  ENCODER = tiktoken.get_encoding('o200k_base')
  tokens = ENCODER.encode(text)
  return ENCODER.decode(tokens[:token_limit])


def retrieval_pairs(data: list[dict], top_k: int, max_output_tokens: int) -> list[dict]:
  results = []
  for item in data:
    contexts = item['candidates'][:top_k]
    combined_segments = '/n/n/'.join(ctx.get('doc', {}).get('segment', '') for ctx in contexts)
    prompt_text = item['query']['text']
    truncated_segments = truncate_to_tokens(text=combined_segments, token_limit=max_output_tokens)
    pair = {'prompt': prompt_text, 'answer': truncated_segments}
    results.append(pair)
  return [results]


def merge_json_files(stored_dir: Path, merged_filename: str | Path) -> None:
  merged_path = Path(merged_filename)
  merged_path.parent.mkdir(parents=True, exist_ok=True)
  merged_target = merged_path.resolve()
  merged_data = []
  for json_file in stored_dir.glob('*.json'):
    if json_file.resolve() == merged_target:
      continue
    data = json.loads(json_file.read_text(encoding='utf-8'))
    merged_data.extend(data if isinstance(data, list) else [data])
  if merged_data:
    with merged_path.open('w', encoding='utf-8') as f:
      json.dump(merged_data, f, indent=2, ensure_ascii=False)
    print(f'Merged JSON files into {merged_path}')


if __name__ == '__main__':
  records = retrieval_pairs(data, top_k=top_k, max_output_tokens=max_output_tokens)
  if stored_dir is not None:
    stored_path = stored_dir / f'{input_file.stem}.json'
    stored_path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding='utf-8')
  if stored_dir is not None and output_path is not None:
    merge_json_files(stored_dir=stored_dir, merged_filename=output_path)
  else:
    print(json.dumps(records, indent=2))
