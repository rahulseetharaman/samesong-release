import json
import sys
from pathlib import Path

from po6.ps import PromptSensitivity

input_file = Path(sys.argv[1])
output_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else None
ollama_port = sys.argv[3] if len(sys.argv) > 3 else 11434
model_id = sys.argv[4] if len(sys.argv) > 4 else 'google/gemma-3-1b-it'
ollama_host = sys.argv[5] if len(sys.argv) > 5 else 'localhost'

with input_file.open(encoding='utf-8') as f:
  sets = json.load(f)

trace = PromptSensitivity(model_id, ollama_host=ollama_host, ollama_port=ollama_port).from_pair_sets(
  sets, output_dir=output_dir
)
print(json.dumps(trace, indent=2))
