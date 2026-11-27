import json
from argparse import ArgumentParser
from pathlib import Path

from nuggetizer.core.metrics import calculate_global_metrics, calculate_nugget_scores


def parse_args() -> object:
  parser = ArgumentParser(description='Calculate nugget metrics for records.')
  parser.add_argument('--input_path', type=str, required=True, help='Path to input JSON file or directory.')
  parser.add_argument('--output_dir', type=str, required=True, help='Path to output directory.')
  parser.add_argument(
    '--pattern',
    type=str,
    default='*.json',
    help='Glob pattern for directory input (default: *.json).',
  )
  return parser.parse_args()


def is_nugget_record(record: dict) -> bool:
  return 'qid' in record and 'nuggets' in record


def load_records(path: Path, strict: bool) -> list[dict] | None:
  payload = json.loads(path.read_text(encoding='utf-8'))
  if not isinstance(payload, list):
    if strict:
      raise TypeError(f'Expected list payload in {path}, got {type(payload).__name__}')
    return None
  records = [entry for entry in payload if isinstance(entry, dict) and is_nugget_record(entry)]
  if not records:
    if strict:
      raise ValueError(f'No nugget records found in {path}')
    return None
  return records


def process_records(records: list[dict]) -> list[dict]:
  for record in records:
    metrics = calculate_nugget_scores(record['qid'], record['nuggets'])
    record['metrics'] = {
      'qid': metrics.qid,
      'strict_vital_score': metrics.strict_vital_score,
      'strict_all_score': metrics.strict_all_score,
      'vital_score': metrics.vital_score,
      'all_score': metrics.all_score,
    }
  return records


def relative_subpath(path: Path) -> Path:
  if 'assignment' in path.parts:
    assignment_idx = path.parts.index('assignment')
    return Path(*path.parts[assignment_idx + 1 :])
  return Path(path.name)


def output_path_for(input_file: Path, output_dir: Path) -> Path:
  return output_dir / relative_subpath(input_file)


def iter_input_files(input_path: Path, pattern: str) -> list[Path]:
  if input_path.is_dir():
    return sorted(input_path.rglob(pattern), key=lambda p: p.as_posix())
  return [input_path]


def write_metrics_output(output_path: Path, processed_records: list[dict]) -> dict:
  global_metrics = calculate_global_metrics(processed_records)
  output_data = [{'global_metrics': global_metrics}] + processed_records
  output_path.parent.mkdir(parents=True, exist_ok=True)
  with output_path.open('w', encoding='utf-8') as f:
    json.dump(output_data, f, indent=2)
  return global_metrics


def main() -> None:
  args = parse_args()
  input_path = Path(args.input_path)
  output_dir = Path(args.output_dir)
  output_dir.mkdir(parents=True, exist_ok=True)

  if not input_path.exists():
    raise FileNotFoundError(f'Input path not found: {input_path}')

  input_files = iter_input_files(input_path, args.pattern)
  if not input_files:
    raise ValueError(f'No files matched {args.pattern} under {input_path}')

  processed_files: list[Path] = []
  skipped_files: list[Path] = []
  all_records: list[dict] = []
  strict = input_path.is_file()

  for input_file in input_files:
    records = load_records(input_file, strict=strict)
    if records is None:
      skipped_files.append(input_file)
      continue
    processed_records = process_records(records)
    output_path = output_path_for(input_file, output_dir)
    write_metrics_output(output_path, processed_records)
    processed_files.append(input_file)
    all_records.extend(processed_records)

  if input_path.is_dir():
    if not processed_files:
      raise ValueError(f'No nugget records found under {input_path}')
    summary = {
      'global_metrics': calculate_global_metrics(all_records),
      'files_processed': len(processed_files),
      'records_processed': len(all_records),
      'files_skipped': len(skipped_files),
    }
    summary_path = output_dir / relative_subpath(input_path) / 'summary.json'
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open('w', encoding='utf-8') as f:
      json.dump(summary, f, indent=2)
    if skipped_files:
      print(f'Skipped {len(skipped_files)} files without nugget records.')


if __name__ == '__main__':
  main()
