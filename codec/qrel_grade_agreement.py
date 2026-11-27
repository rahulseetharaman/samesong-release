"""
Agreement between the LLM pointwise relevance judge and human qrels (CODEC).

qd_pair_correlation.py grades each retrieved (topic, doc) pair 0-3 with an LLM
and caches the grades. CODEC ships graded human qrels on the same 0-3 scale, so
wherever a graded doc is also in the judged pool we can compare the two directly.

Note the pool restriction: only docs a human actually judged can enter this
comparison, so the numbers describe agreement on judged documents, not on the
full retrieved set.

Usage:
    python codec/qrel_grade_agreement.py
"""
import json
import collections
from pathlib import Path

import numpy as np
import ir_datasets
from scipy.stats import spearmanr, kendalltau, pearsonr, ttest_1samp
from sklearn.metrics import cohen_kappa_score

CODEC_DIR = Path(__file__).parent
CACHE_PATH = CODEC_DIR / 'qd_correlation' / 'grade_cache.json'
OUT_PATH = CODEC_DIR / 'correlation' / 'qrel_grade_agreement_codec.json'
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

qrels = collections.defaultdict(dict)
for r in ir_datasets.load('codec').qrels_iter():
    qrels[r.query_id][r.doc_id] = r.relevance

cache = json.loads(CACHE_PATH.read_text())
rows = []
for key, grade in cache.items():
    qid, docid = key.split('||')
    if docid in qrels.get(qid, {}):
        rows.append((qid, qrels[qid][docid], grade))

human = np.array([r[1] for r in rows])
llm = np.array([r[2] for r in rows])
n_topics = len(set(r[0] for r in rows))

print(f"n = {len(rows)} judged (topic, doc) pairs over {n_topics} topics")
print(f"  ({len(cache)} docs graded in total; the rest are unjudged by humans)\n")

out = {
    'dataset': 'codec',
    'judge': 'zai-org/GLM-4.7 (0-3 pointwise, UMBRELA-style)',
    'n_pairs': len(rows),
    'n_topics': n_topics,
    'n_graded_total': len(cache),
    'pooled': {},
    'binarized': {},
    'per_topic': {},
}

print("--- Pooled over judged documents ---")
for name, fn in (('spearman', spearmanr), ('kendall', kendalltau), ('pearson', pearsonr)):
    stat, p = fn(human, llm)
    out['pooled'][name] = {'r': float(stat), 'p': float(p)}
    print(f"  {name:9s} = {stat:+.4f}  (p={p:.3g})")

out['pooled'].update({
    'kappa_linear': float(cohen_kappa_score(human, llm, weights='linear')),
    'kappa_quadratic': float(cohen_kappa_score(human, llm, weights='quadratic')),
    'exact_agreement': float((human == llm).mean()),
    'within_one': float((abs(human - llm) <= 1).mean()),
    'human_mean': float(human.mean()),
    'llm_mean': float(llm.mean()),
})
print(f"  kappa_lin = {out['pooled']['kappa_linear']:+.4f}   "
      f"kappa_quad = {out['pooled']['kappa_quadratic']:+.4f}")
print(f"  exact = {out['pooled']['exact_agreement']:.3f}   "
      f"within-1 = {out['pooled']['within_one']:.3f}")
print(f"  human mean = {human.mean():.3f}   LLM mean = {llm.mean():.3f}")

print("\n--- Binarized ---")
for thr in (1, 2):
    hb, mb = (human >= thr).astype(int), (llm >= thr).astype(int)
    tp = int(((hb == 1) & (mb == 1)).sum())
    fp = int(((hb == 0) & (mb == 1)).sum())
    fn_ = int(((hb == 1) & (mb == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn_) if tp + fn_ else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    entry = {'kappa': float(cohen_kappa_score(hb, mb)), 'accuracy': float((hb == mb).mean()),
             'precision': prec, 'recall': rec, 'f1': f1}
    out['binarized'][f'rel_ge_{thr}'] = entry
    print(f"  rel>={thr}: kappa={entry['kappa']:+.4f} acc={entry['accuracy']:.3f} "
          f"P={prec:.3f} R={rec:.3f} F1={f1:.3f}")

# Variants are nested in topics, so pool within-topic rather than across.
by_topic = collections.defaultdict(list)
for qid, h, m in rows:
    by_topic[qid].append((h, m))

per_topic_r = []
for qid, group in by_topic.items():
    if len(group) < 5:
        continue
    x = [a for a, _ in group]
    y = [b for _, b in group]
    if len(set(x)) < 2 or len(set(y)) < 2:
        continue
    r, _ = spearmanr(x, y)
    if not np.isnan(r):
        per_topic_r.append({'qid': qid, 'r': float(r), 'n': len(group)})

rs = np.array([t['r'] for t in per_topic_r])
z = np.arctanh(np.clip(rs, -0.999, 0.999))
t_stat, t_p = ttest_1samp(z, 0.0)
out['per_topic'] = {
    'n_topics': len(rs),
    'mean_r_fisher_z': float(np.tanh(z.mean())),
    'median_r': float(np.median(rs)),
    'frac_positive': float((rs > 0).mean()),
    't_stat': float(t_stat), 'p': float(t_p),
    'per_topic': per_topic_r,
}
print(f"\n--- Within-topic Spearman ({len(rs)} topics) ---")
print(f"  mean (Fisher-z) = {out['per_topic']['mean_r_fisher_z']:+.4f}   "
      f"median = {out['per_topic']['median_r']:+.4f}   p = {t_p:.3g}")
print(f"  {out['per_topic']['frac_positive']:.0%} of topics positive")

cm = np.zeros((4, 4), int)
for _, h, m in rows:
    cm[h, m] += 1
out['confusion_matrix'] = cm.tolist()
print("\n--- Confusion (rows = human qrel, cols = LLM grade) ---")
print("        LLM0  LLM1  LLM2  LLM3   total")
for i in range(4):
    print(f"  qrel{i} " + "".join(f"{cm[i, j]:6d}" for j in range(4)) + f"{cm[i].sum():8d}")

OUT_PATH.write_text(json.dumps(out, indent=2))
print(f"\nSaved to {OUT_PATH}")
