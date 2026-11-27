"""
Correlate LLM pointwise relevance judgments with nugget-based evaluation.

In the `ret` paradigm the "answer" scored by the nugget pipeline IS the
concatenation of the top-k retrieved documents (see 08_prep_retrieval_answers.py).
So both sides measure the same document set two different ways:

  x = mean LLM relevance grade (0-3) over the docs retrieved for a query variant
  y = nugget score of the answer built from those exact docs

Unit of analysis is (topic, query variant). Retrieval file entry i corresponds
positionally to metrics file entry i+1 (entry 0 is global_metrics).

Docs are graded against the ORIGINAL topic query, not the variant text, because
the nugget set is defined at the topic level. That also makes a grade reusable
across variants and reformulators, so grades are cached by (qid, doc_id).

Usage:
    python codec/qd_pair_correlation.py --reformulators big mini
    python codec/qd_pair_correlation.py --max_topics 5      # quick smoke run
"""
import json
import os
import re
import sys
import numpy as np
from pathlib import Path
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from scipy.stats import spearmanr, kendalltau, pearsonr, ttest_1samp
from dotenv import load_dotenv

CODEC_DIR = Path(__file__).parent
env_path = CODEC_DIR.parent / '.env'
load_dotenv(env_path) if env_path.exists() else load_dotenv()

parser = ArgumentParser()
parser.add_argument('--reformulators', nargs='+', default=['big', 'mini'],
                    help='Reformulators to analyze (must have both retrieval and metrics)')
parser.add_argument('--paradigm', type=str, default='ret', choices=['ret'],
                    help='Only ret is supported: its answers are the retrieved docs')
parser.add_argument('--top_k', type=int, default=5,
                    help='Docs per variant; must match 08_prep_retrieval_answers.py --top_k')
parser.add_argument('--llm_judge', type=str, default='deepinfra',
                    choices=['deepinfra', 'gpt4o_mini', 'gpt4o'])
parser.add_argument('--deepinfra_api_key', type=str, default=None)
parser.add_argument('--deepinfra_model', type=str, default='zai-org/GLM-4.7')
parser.add_argument('--max_topics', type=int, default=None,
                    help='Limit topics per reformulator (for quick runs)')
parser.add_argument('--workers', type=int, default=16,
                    help='Parallel grading requests')
parser.add_argument('--no_thinking', action='store_true',
                    help='Disable GLM reasoning mode: ~60x cheaper and faster, '
                         'but the judge deliberates less')
parser.add_argument('--output_dir', type=str, default='codec/qd_correlation')
args = parser.parse_args()

OUTPUT_DIR = Path(args.output_dir)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_PATH = OUTPUT_DIR / 'grade_cache.json'

print("=" * 70)
print("Query-Document Relevance x Nugget Score Correlation")
print("=" * 70)
print(f"Paradigm: {args.paradigm} | judge: {args.llm_judge} | top_k: {args.top_k}")
print(f"Unit of analysis: (topic, query variant)\n")

# ============================================================================
# Step 1: Topic queries
# ============================================================================

topic_queries = {}
try:
    import ir_datasets
    for q in ir_datasets.load('codec').queries_iter():
        topic_queries[q.query_id] = q.query
    print(f"Loaded {len(topic_queries)} topic queries from ir_datasets")
except Exception as e:
    print(f"ir_datasets unavailable ({e}); falling back to query text in metrics files")

# ============================================================================
# Step 2: Build (topic, variant) records
# ============================================================================


def metrics_dir_for(reformulator: str) -> Path:
    return CODEC_DIR / 'metrics' / args.paradigm / reformulator / args.paradigm / reformulator


records = []          # {reformulator, qid, variant, doc_keys, nuggets}
doc_texts = {}        # "qid||docid" -> graded text
skipped_topics = defaultdict(list)
active_reformulators = []

for ref in args.reformulators:
    ret_dir = CODEC_DIR / 'retrieval' / ref
    met_dir = metrics_dir_for(ref)

    if not ret_dir.exists():
        print(f"  ! {ref}: no retrieval dir ({ret_dir}) - skipping")
        continue
    if not met_dir.exists():
        print(f"  ! {ref}: no nugget metrics ({met_dir}) - skipping")
        continue

    topic_files = sorted(ret_dir.glob('*.json'))
    if args.max_topics:
        topic_files = topic_files[:args.max_topics]

    n_variants = 0
    for ret_file in topic_files:
        qid = ret_file.stem
        met_file = met_dir / f'assigned_{qid}.json'
        if not met_file.exists():
            skipped_topics[ref].append(qid)
            continue

        retrieval = json.loads(ret_file.read_text(encoding='utf-8'))
        met_entries = json.loads(met_file.read_text(encoding='utf-8'))[1:]  # drop global_metrics

        n = min(len(retrieval), len(met_entries))
        if len(retrieval) != len(met_entries):
            print(f"  ~ {ref}/{qid}: {len(retrieval)} retrieval vs {len(met_entries)} "
                  f"metrics entries; using first {n}")

        query_text = topic_queries.get(qid) or met_entries[0].get('query', '')
        if not query_text:
            skipped_topics[ref].append(qid)
            continue

        for i in range(n):
            candidates = retrieval[i].get('candidates', [])[:args.top_k]
            doc_keys = []
            for cand in candidates:
                docid = cand.get('docid')
                if not docid:
                    continue
                doc = cand.get('doc', {})
                title, segment = doc.get('title', ''), doc.get('segment', '')
                text = f"{title}\n{segment}".strip() if title else segment
                if not text:
                    continue
                key = f"{qid}||{docid}"
                doc_texts.setdefault(key, (query_text, text))
                doc_keys.append(key)

            if not doc_keys:
                continue

            metrics = met_entries[i].get('metrics', {}) or {}
            records.append({
                'reformulator': ref,
                'qid': qid,
                'variant': i,
                'doc_keys': doc_keys,
                'all_score': metrics.get('all_score'),
                'vital_score': metrics.get('vital_score'),
            })
            n_variants += 1

    active_reformulators.append(ref)
    print(f"  {ref}: {len(topic_files)} topics -> {n_variants} (topic, variant) points")

if not records:
    sys.exit("No records built. Check that retrieval and metrics dirs line up.")

print(f"\n{len(records)} total points | {len(doc_texts)} unique (topic, doc) pairs to grade")
for ref, topics in skipped_topics.items():
    print(f"  ! {ref}: {len(topics)} topics skipped (missing metrics file)")

# ============================================================================
# Step 3: Grade unique documents
# ============================================================================


def parse_grade(text: str):
    """Pull a 0-3 grade out of a model response."""
    if not text:
        return None

    text = re.sub(r'^```(?:json)?|```$', '', text.strip(), flags=re.MULTILINE).strip()

    try:
        data = json.loads(text)
        for key in ('score', 'relevance', 'grade', 'rating'):
            val = data.get(key)
            if isinstance(val, int) and 0 <= val <= 3:
                return val
    except (json.JSONDecodeError, AttributeError, TypeError):
        pass

    for key in ('score', 'relevance', 'grade', 'rating'):
        m = re.search(rf'"{key}"\s*:\s*([0-3])', text)
        if m:
            return int(m.group(1))

    m = re.search(r'(?:score|rating|grade|relevance)\D{0,10}?([0-3])', text, re.IGNORECASE)
    if m:
        return int(m.group(1))

    # Standalone digit on its own line, ignoring "1." enumeration in reasoning
    for line in text.splitlines():
        line = line.strip()
        if line in ('0', '1', '2', '3'):
            return int(line)

    return None


PROMPT = """Rate how well this document answers the query, 0-3.

Query: {query}

Document: {doc}

0 = irrelevant
1 = touches the topic, does not answer it
2 = partially answers it
3 = directly and substantially answers it

Reply with JSON only: {{"score": N}}"""


def grade_doc(query: str, doc: str):
    prompt = PROMPT.format(query=query[:300], doc=doc[:1500])

    if args.llm_judge == 'deepinfra':
        from openai import OpenAI
        api_key = args.deepinfra_api_key or os.environ.get('DEEPINFRA_TOKEN')
        if not api_key:
            raise ValueError("Set DEEPINFRA_TOKEN in .env or pass --deepinfra_api_key")
        client = OpenAI(api_key=api_key, base_url="https://api.deepinfra.com/v1/openai")
        model = args.deepinfra_model
    else:
        from openai import OpenAI
        client = OpenAI()
        model = "gpt-4o-mini" if args.llm_judge == 'gpt4o_mini' else "gpt-4o"

    # GLM-4.7 is a reasoning model: it emits chain-of-thought in reasoning_content
    # before content, so max_tokens must cover the thinking or content comes back empty.
    extra = {"chat_template_kwargs": {"enable_thinking": False}} if args.no_thinking else {}
    max_tokens = 64 if args.no_thinking else 2000

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You output only a JSON object. No prose."},
                {"role": "user", "content": prompt},
            ],
            max_tokens=max_tokens,
            temperature=0.0,
            timeout=120,
            extra_body=extra,
        )
        choice = response.choices[0]
        content = (choice.message.content or "").strip()
        if content:
            return parse_grade(content)
        # Empty content after truncation means the answer never arrived; don't
        # guess from half-finished reasoning.
        if choice.finish_reason == 'length':
            return None
        return parse_grade(getattr(choice.message, 'reasoning_content', None) or "")
    except Exception as e:
        print(f"    ! grading error: {type(e).__name__}: {str(e)[:120]}")
        return None


cache = {}
if CACHE_PATH.exists():
    # Only successful grades are kept, so past failures are retried
    cache = {k: v for k, v in json.loads(CACHE_PATH.read_text()).items() if v is not None}
    print(f"Loaded {len(cache)} cached grades from {CACHE_PATH}")

todo = [k for k in doc_texts if k not in cache]
print(f"\nGrading {len(todo)} documents ({len(doc_texts) - len(todo)} cached), "
      f"{args.workers} workers...")

if todo:
    done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(grade_doc, *doc_texts[k]): k for k in todo}
        for fut in as_completed(futures):
            key = futures[fut]
            try:
                grade = fut.result()
            except Exception:
                grade = None
            if grade is not None:
                cache[key] = grade
            done += 1
            if done % 25 == 0 or done == len(todo):
                print(f"  {done}/{len(todo)}")
                CACHE_PATH.write_text(json.dumps(cache))

    CACHE_PATH.write_text(json.dumps(cache))

n_graded = sum(1 for k in doc_texts if cache.get(k) is not None)
print(f"Graded {n_graded}/{len(doc_texts)} documents "
      f"({100 * n_graded / len(doc_texts):.0f}%)")

# ============================================================================
# Step 4: Aggregate to (topic, variant) and correlate
# ============================================================================

print(f"\n{'=' * 70}")
print("Correlations")
print(f"{'=' * 70}")

results = {
    'config': {
        'paradigm': args.paradigm,
        'llm_judge': args.llm_judge,
        'model': args.deepinfra_model if args.llm_judge == 'deepinfra' else args.llm_judge,
        'top_k': args.top_k,
        'unit_of_analysis': '(topic, query_variant)',
        'graded_against': 'original topic query',
    },
    'grading_stats': {
        'unique_docs': len(doc_texts),
        'graded': n_graded,
        'total_points': len(records),
    },
    'correlations': {},
}

AGGREGATIONS = {'mean': np.mean, 'sum': np.sum, 'max': np.max}

for ref in active_reformulators:
    ref_records = [r for r in records if r['reformulator'] == ref]

    rows, dropped = [], 0
    for rec in ref_records:
        grades = [cache[k] for k in rec['doc_keys'] if cache.get(k) is not None]
        if not grades or rec['all_score'] is None:
            dropped += 1
            continue
        rows.append({
            'qid': rec['qid'],
            'grades': grades,
            'all_score': rec['all_score'],
            'vital_score': rec['vital_score'],
        })

    if len(rows) < 3:
        print(f"\n{ref}: insufficient data ({len(rows)} points)")
        results['correlations'][ref] = {'status': 'insufficient_data', 'n': len(rows)}
        continue

    print(f"\n{ref}  (n={len(rows)} variants" + (f", {dropped} dropped)" if dropped else ")"))

    ref_out = {'n': len(rows), 'dropped': dropped, 'by_aggregation': {}}

    for agg_name, agg_fn in AGGREGATIONS.items():
        x = [float(agg_fn(r['grades'])) for r in rows]
        agg_out = {'llm_grade_mean': float(np.mean(x)), 'llm_grade_std': float(np.std(x))}

        for score_name in ('all_score', 'vital_score'):
            y = [r[score_name] for r in rows]
            if any(v is None for v in y):
                continue
            y = [float(v) for v in y]

            if len(set(x)) < 2 or len(set(y)) < 2:
                agg_out[score_name] = {'status': 'constant_input'}
                continue

            sr, sp = spearmanr(x, y)
            kt, kp = kendalltau(x, y)
            pr, pp = pearsonr(x, y)
            agg_out[score_name] = {
                'spearman': {'r': float(sr), 'p': float(sp)},
                'kendall': {'tau': float(kt), 'p': float(kp)},
                'pearson': {'r': float(pr), 'p': float(pp)},
            }

            if agg_name == 'mean':
                sig = '*' if sp < 0.05 else ' '
                print(f"  {score_name:12s} Spearman r={sr:+.4f} p={sp:.4g} {sig}"
                      f"   Kendall tau={kt:+.4f} p={kp:.4g}"
                      f"   Pearson r={pr:+.4f} p={pp:.4g}")

        ref_out['by_aggregation'][agg_name] = agg_out

    # Within-topic: variants are nested in topics, so pooling confounds
    # "which topics are easy" with "which variants retrieved well".
    by_topic = defaultdict(list)
    for r in rows:
        by_topic[r['qid']].append(r)

    topic_rs = []
    for qid, group in by_topic.items():
        if len(group) < 4:
            continue
        x = [float(np.mean(g['grades'])) for g in group]
        y = [float(g['all_score']) for g in group]
        if len(set(x)) < 2 or len(set(y)) < 2:
            continue
        r_val, _ = spearmanr(x, y)
        if not np.isnan(r_val):
            topic_rs.append({'qid': qid, 'r': float(r_val), 'n': len(group)})

    if len(topic_rs) >= 3:
        rs = np.array([t['r'] for t in topic_rs])
        # Average over Fisher-z, then transform back
        z = np.arctanh(np.clip(rs, -0.999, 0.999))
        pooled_r = float(np.tanh(z.mean()))
        t_stat, t_p = ttest_1samp(z, 0.0)
        frac_pos = float((rs > 0).mean())

        sig = '*' if t_p < 0.05 else ' '
        print(f"  within-topic (mean over {len(topic_rs)} topics, all_score):")
        print(f"    Spearman r={pooled_r:+.4f}  p={t_p:.4g} {sig}"
              f"   median={np.median(rs):+.4f}   {frac_pos:.0%} of topics positive")

        ref_out['within_topic'] = {
            'n_topics': len(topic_rs),
            'mean_r_fisher_z': pooled_r,
            'median_r': float(np.median(rs)),
            'frac_positive': frac_pos,
            't_stat': float(t_stat),
            'p': float(t_p),
            'per_topic': topic_rs,
        }
    else:
        print(f"  within-topic: too few usable topics ({len(topic_rs)})")
        ref_out['within_topic'] = {'status': 'insufficient_topics', 'n_topics': len(topic_rs)}

    # Secondary aggregations, printed so nothing is hidden
    extras = []
    for agg_name in ('sum', 'max'):
        entry = ref_out['by_aggregation'].get(agg_name, {}).get('all_score', {})
        if 'spearman' in entry:
            extras.append(f"{agg_name}: r={entry['spearman']['r']:+.4f} "
                          f"p={entry['spearman']['p']:.4g}")
    if extras:
        print(f"  (all_score vs other aggregations - {'; '.join(extras)})")

    results['correlations'][ref] = ref_out

out_file = OUTPUT_DIR / f'qd_correlation_{args.paradigm}.json'
out_file.write_text(json.dumps(results, indent=2))
print(f"\nSaved to {out_file}")
