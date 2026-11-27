import json
from argparse import ArgumentParser
from pathlib import Path

parser = ArgumentParser()
parser.add_argument('--input_dir', type=str, required=True, help='Directory containing nugget JSON files.')
args = parser.parse_args()
input_dir = Path(args.input_dir)
run_folder = input_dir.name
run_path = input_dir.parent
output_dir = Path('nuggets_concat') / f'{run_path}' / f'{run_folder}.json'


def concat_nuggets(path: str) -> dict[str, object] | list[dict[str, object]]:
  """Return all nuggets from JSON files in ``path`` while removing duplicates."""
  base_path = Path(path)
  files = sorted(p for p in base_path.glob('*.json') if p.is_file())

  if not files:
    results: list[dict[str, object]] = []
    for child in sorted(p for p in base_path.iterdir() if p.is_dir() and p.name != 'costs'):
      child_result = concat_nuggets(str(child))
      if isinstance(child_result, list):
        results.extend(child_result)
      else:
        results.append(child_result)
    if results:
      return results
    return []

  query = None
  qid = None
  unique_nuggets: list[dict[str, str]] = []
  seen = set()

  for file_path in files:
    with file_path.open(encoding='utf-8') as infile:
      data = json.load(infile)

    query = query or data.get('query')
    qid = qid or data.get('qid')

    for nugget in data.get('nuggets', []):
      if not isinstance(nugget, dict):
        continue

      dedupe_key = json.dumps(nugget, sort_keys=True)
      if dedupe_key in seen:
        continue
      seen.add(dedupe_key)
      unique_nuggets.append(nugget)

  return {'query': query, 'qid': qid, 'nuggets': unique_nuggets}


if __name__ == '__main__':
  result = concat_nuggets(str(input_dir))
  output_dir.parent.mkdir(parents=True, exist_ok=True)
  with output_dir.open('w', encoding='utf-8') as outfile:
    json.dump(result, outfile, indent=2, ensure_ascii=False)
