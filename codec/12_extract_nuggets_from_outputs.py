"""
Extract nuggets from gen/ret/rag outputs (instead of ground-truth docs).

For each topic, treats every query-variant answer as a 'document' and
iteratively builds a nugget list using the same prompts as the nuggetizer
library.  Uses the Z.AI OpenAI-compatible endpoint with glm-4.7-flashx.

Usage:
    # Gen
    python codec/12_extract_nuggets_from_outputs.py \
      --input_dir codec/gen/big_big \
      --output codec/glm4/nuggets_gen_big_big.json

    # Ret
    python codec/12_extract_nuggets_from_outputs.py \
      --input_dir codec/ret/big \
      --output codec/glm4/nuggets_ret_big.json

    # RAG
    python codec/12_extract_nuggets_from_outputs.py \
      --input_dir codec/rag/big_big/gpt-4o/retrieval/big \
      --output codec/glm4/nuggets_rag_big_big.json
"""
import ast
import json
import time
from argparse import ArgumentParser
from pathlib import Path

import tiktoken
from dotenv import load_dotenv
import os

load_dotenv()

from openai import OpenAI

ENCODER = tiktoken.get_encoding('o200k_base')

parser = ArgumentParser()
parser.add_argument('--input_dir', type=str, required=True,
                    help='Directory with topic answer files (gen/ret/rag)')
parser.add_argument('--output', type=str, required=True,
                    help='Output path for aggregated nuggets JSON')
parser.add_argument('--model', type=str, default='glm-4.7-flashx',
                    help='Model name for nugget extraction')
parser.add_argument('--max_nuggets', type=int, default=30,
                    help='Maximum nuggets per topic')
parser.add_argument('--window_size', type=int, default=10,
                    help='Documents per creation window')
parser.add_argument('--max_answer_tokens', type=int, default=2048,
                    help='Truncate each answer to this many tokens')
parser.add_argument('--batch_delay', type=float, default=0.0,
                    help='Seconds between topics')
args = parser.parse_args()

INPUT_DIR = Path(args.input_dir)
MODEL = args.model
MAX_NUGGETS = args.max_nuggets
WINDOW_SIZE = args.window_size

client = OpenAI(
    api_key=os.environ['ZAI_API_KEY'],
    base_url='https://api.z.ai/api/paas/v4/',
    timeout=300.0,
)


def truncate_to_tokens(text: str, limit: int) -> str:
    tokens = ENCODER.encode(text)
    if len(tokens) <= limit:
        return text
    return ENCODER.decode(tokens[:limit])


def unwrap_records(data):
    if isinstance(data, dict):
        return [data]
    while isinstance(data, list) and data and isinstance(data[0], list):
        data = data[0]
    return data


def load_topic_answers(path: Path) -> tuple[str, str, list[str]]:
    data = unwrap_records(json.loads(path.read_text(encoding='utf-8')))
    topic_id = data[0]['query']['qid']
    query_text = data[0]['query']['text']
    answers = [truncate_to_tokens(item['answer'], args.max_answer_tokens)
               for item in data]
    return topic_id, query_text, answers


def create_nuggets_prompt(query: str, documents: list[str],
                          current_nuggets: list[str]) -> list[dict]:
    context = '\n'.join(
        f'[{i+1}] {doc}' for i, doc in enumerate(documents)
    )
    content = (
        f'Update the list of atomic nuggets of information (1-12 words), '
        f'if needed, so they best provide the information required for the query. '
        f'Leverage only the initial list of nuggets (if exists) and the provided '
        f'context (this is an iterative process).  Return only the final list of '
        f'all nuggets in a Pythonic list format (even if no updates). Make sure '
        f'there is no redundant information. Ensure the updated nugget list has '
        f'at most {MAX_NUGGETS} nuggets (can be less), keeping only the most vital '
        f'ones. Order them in decreasing order of importance. Prefer nuggets that '
        f'provide more interesting information.\n\n'
        f'Search Query: {query}\n'
        f'Context:\n{context}\n'
        f'Search Query: {query}\n'
        f'Initial Nugget List: {current_nuggets}\n'
        f'Initial Nugget List Length: {len(current_nuggets)}\n\n'
        f'Only update the list of atomic nuggets (if needed, else return as is). '
        f'Do not explain. Always answer in short nuggets (not questions). '
        f'List in the form ["a", "b", ...] and a and b are strings with no mention of ".\n'
        f'Updated Nugget List:'
    )
    return [
        {'role': 'system',
         'content': 'You are NuggetizeLLM, an intelligent assistant that can '
                    'update a list of atomic nuggets to best provide all the '
                    'information required for the query.'},
        {'role': 'user', 'content': content},
    ]


def score_nuggets_prompt(query: str, nuggets: list[str]) -> list[dict]:
    content = (
        f'Based on the query, label each of the {len(nuggets)} nuggets either '
        f'a vital or okay based on the following criteria. Vital nuggets represent '
        f'concepts that must be present in a "good" answer; on the other hand, okay '
        f'nuggets contribute worthwhile information about the target but are not '
        f'essential. Return the list of labels in a Pythonic list format (type: '
        f'List[str]). The list should be in the same order as the input nuggets. '
        f'Make sure to provide a label for each nugget.\n\n'
        f'Search Query: {query}\n'
        f'Nugget List: {nuggets}\n\n'
        f'Only return the list of labels (List[str]). Do not explain.\n'
        f'Labels:'
    )
    return [
        {'role': 'system',
         'content': 'You are NuggetizeScoreLLM, an intelligent assistant that '
                    'can label a list of atomic nuggets based on their importance '
                    'for a given search query.'},
        {'role': 'user', 'content': content},
    ]


class ContentFilterError(Exception):
    pass


def llm_call(messages: list[dict], retries: int = 10) -> str:
    temperature = 0.0
    for attempt in range(retries):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                temperature=temperature,
                max_tokens=4096,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            err_str = str(e)
            if '1301' in err_str or 'contentFilter' in err_str:
                raise ContentFilterError(f'Content filter triggered') from e
            print(f'  LLM error (attempt {attempt+1}): {e}')
            temperature = 0.2
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f'LLM call failed after {retries} attempts')


def parse_python_list(text: str) -> list[str]:
    text = text.replace('```python', '').replace('```', '').strip()
    return ast.literal_eval(text)


def extract_nuggets_for_topic(query: str, answers: list[str]) -> list[dict] | None:
    current_nuggets: list[str] = []

    for start in range(0, len(answers), WINDOW_SIZE):
        end = min(start + WINDOW_SIZE, len(answers))
        window = answers[start:end]
        messages = create_nuggets_prompt(query, window, current_nuggets)

        for attempt in range(20):
            try:
                raw = llm_call(messages)
                nugget_texts = parse_python_list(raw)
                current_nuggets = nugget_texts[:MAX_NUGGETS]
                break
            except ContentFilterError:
                print('  SKIPPED: content filter triggered')
                return None
            except Exception as e:
                print(f'  Parse error (attempt {attempt+1}): {e}')
                if attempt == 19:
                    print('  WARNING: failed to parse nuggets, keeping previous list')

    if not current_nuggets:
        return []

    messages = score_nuggets_prompt(query, current_nuggets)
    scored = []
    for attempt in range(20):
        try:
            raw = llm_call(messages)
            labels = parse_python_list(raw)
            for text, label in zip(current_nuggets, labels):
                scored.append({'text': text, 'importance': label.lower()})
            break
        except ContentFilterError:
            print('  SKIPPED scoring: content filter triggered, defaulting to okay')
            scored = [{'text': t, 'importance': 'okay'} for t in current_nuggets]
            break
        except Exception as e:
            print(f'  Score parse error (attempt {attempt+1}): {e}')
            if attempt == 19:
                scored = [{'text': t, 'importance': 'okay'} for t in current_nuggets]

    scored.sort(key=lambda x: (0 if x['importance'] == 'vital' else 1))
    return scored[:MAX_NUGGETS]


def main():
    topic_files = sorted(INPUT_DIR.glob('*.json'))
    print(f'Input: {INPUT_DIR} ({len(topic_files)} topics)')
    print(f'Model: {MODEL}')

    all_records = []
    for topic_file in topic_files:
        topic_id, query_text, answers = load_topic_answers(topic_file)
        print(f'{topic_id}: {len(answers)} answers, extracting nuggets...')

        nuggets = extract_nuggets_for_topic(query_text, answers)
        if nuggets is None:
            print(f'  → SKIPPED (content filter)')
            continue
        record = {
            'qid': topic_id,
            'query': query_text,
            'nuggets': nuggets,
        }
        all_records.append(record)
        print(f'  → {len(nuggets)} nuggets '
              f'({sum(1 for n in nuggets if n["importance"]=="vital")} vital, '
              f'{sum(1 for n in nuggets if n["importance"]=="okay")} okay)')

        if args.batch_delay > 0:
            time.sleep(args.batch_delay)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(all_records, indent=2, ensure_ascii=False),
                        encoding='utf-8')
    print(f'\nWrote {len(all_records)} topics, '
          f'{sum(len(r["nuggets"]) for r in all_records)} total nuggets → {out_path}')


if __name__ == '__main__':
    main()
