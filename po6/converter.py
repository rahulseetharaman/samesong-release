import json
from argparse import ArgumentParser
from pathlib import Path

import xmltodict

parser = ArgumentParser()
parser.add_argument('--input_file', type=str, required=True, help='Path to the XML file')
parser.add_argument('--out_dir', type=str, required=True, help='Output directory')
args = parser.parse_args()
Path(args.out_dir).mkdir(parents=True, exist_ok=True)

dict = xmltodict.parse(Path(args.input_file).open().read())
out = [
  {
    'number': int(topic['@number']),
    'description': topic['description'],
  }
  for topic in dict[next(iter(dict.keys()))]['topic']
]
with Path(args.out_dir, f'{Path(args.input_file).stem}.json').open('w') as f:
  json.dump(out, f)
