import json
from argparse import ArgumentParser
from pathlib import Path

parser = ArgumentParser()
parser.add_argument('--input_file', type=str, required=True)
parser.add_argument('--stored_dir', type=str, required=True)
parser.add_argument('--output_file', type=str, required=True)
args = parser.parse_args()

stored_dir = Path(args.stored_dir)
stored_dir.mkdir(parents=True, exist_ok=True)
output_file = Path(args.output_file)
output_file.parent.mkdir(parents=True, exist_ok=True)


def converter(data: list[dict]) -> list[list[dict]]:
  return [[{'prompt': s['pair']['query'], 'answer': s['pair']['answer']} for item in data for s in item['set']]]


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
  input_path = Path(args.input_file)
  data = json.loads(input_path.read_text(encoding='utf-8'))
  stored_path = stored_dir / f'{input_path.stem}.json'
  stored_path.write_text(json.dumps(converter(data), ensure_ascii=False, indent=2), encoding='utf-8')
  merge_json_files(stored_dir=stored_dir, merged_filename=f'{output_file}.json')
