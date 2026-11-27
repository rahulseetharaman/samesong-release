import json
from argparse import ArgumentParser
from pathlib import Path


def aggregate_json_files(input_folder: str, output_file: str) -> None:
  aggregated_data = []

  json_files = Path(input_folder).glob('*.json')

  for json_file in json_files:
    with Path(json_file).open(encoding='utf-8') as f:
      data = json.load(f)

      if isinstance(data, dict):
        data['_source_file'] = json_file.name
      aggregated_data.append(data)

  output_path = Path(output_file)
  output_path.parent.mkdir(parents=True, exist_ok=True)
  with output_path.open('w', encoding='utf-8') as f:
    json.dump(aggregated_data, f, indent=2)
  print(f'Aggregated {len(aggregated_data)} JSON files into {output_file}')


def main() -> None:
  parser = ArgumentParser(description='Aggregate JSON files from a folder into a single JSON file.')
  parser.add_argument('--input_folder', type=str, required=True, help='Path to the folder containing JSON files.')
  parser.add_argument('--output_file', type=str, required=True, help='Path to the output aggregated JSON file.')
  args = parser.parse_args()

  aggregate_json_files(args.input_folder, args.output_file)


if __name__ == '__main__':
  main()
