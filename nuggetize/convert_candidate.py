import json
import pickle
from argparse import ArgumentParser
from pathlib import Path

TOP_K = 10
parser = ArgumentParser()
parser.add_argument('--trec_path', type=Path)
parser.add_argument('--collection_path', type=Path)
parser.add_argument('--query_path', type=Path)
parser.add_argument('--output_dir', type=Path)

TREC_PATH: Path = parser.parse_args().trec_path
COLLECTION_PATH: Path = parser.parse_args().collection_path
QUERY_PATH: Path = parser.parse_args().query_path
OUTPUT_DIR: Path = parser.parse_args().output_dir

OUTPUT_PATH = OUTPUT_DIR / f'{QUERY_PATH.stem}.json'
Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)


def load_queries(path: Path) -> dict[str, str]:
  with path.open('r', encoding='utf-8') as source:
    return {parts[0]: parts[1] for line in source if (parts := line.rstrip('\n').split('\t', 1)) and len(parts) == 2}


def load_ranking(path: Path) -> dict[str, list[tuple[int, str, float]]]:
  ranking: dict[str, list[tuple[int, str, float]]] = {}
  with path.open('r', encoding='utf-8') as source:
    for line in source:
      parts = line.strip().split()
      if not parts:
        continue
      qid, _, docid, rank, score, *_ = parts
      ranking.setdefault(qid, []).append((int(rank), docid, float(score)))
  for entries in ranking.values():
    entries.sort(key=lambda item: item[0])
  return ranking


def build_requests(
  ranking: dict[str, list[tuple[int, str, float]]],
  queries: dict[str, str],
  collection: dict[str, str],
  top_k: int,
) -> list[dict[str, object]]:
  requests: list[dict[str, object]] = []
  for qid, entries in ranking.items():
    candidates: list[dict[str, object]] = []
    for _, docid, score in entries[:top_k]:
      segment = collection.get(docid)
      if segment is None:
        continue
      candidates.append({
        'docid': docid,
        'score': score,
        'doc': {'segment': segment},
      })
    if not candidates:
      continue
    requests.append({
      'query': {'qid': qid, 'text': queries.get(qid, '')},
      'candidates': candidates,
      'candidate_count': len(candidates),
    })
  return requests


def load_collection(path: Path) -> dict[str, str]:
  with path.open('rb') as handle:
    return pickle.load(handle)


def main() -> None:
  queries = load_queries(QUERY_PATH)
  ranking = load_ranking(TREC_PATH)
  collection = load_collection(COLLECTION_PATH)
  requests = build_requests(ranking, queries, collection, TOP_K)
  with OUTPUT_PATH.open('w', encoding='utf-8') as sink:
    json.dump(requests, sink, ensure_ascii=False, indent=2)


if __name__ == '__main__':
  main()
