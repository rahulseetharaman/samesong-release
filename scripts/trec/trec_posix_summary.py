"""
TREC Web Track 2009/2012 summary for "The Same Song Sung Differently" (Appendix C).
Prints mean POSIX per paradigm/configuration (Table 7, Figure 2) from pre-computed
run outputs placed under data/trec_web/done/ (not shipped in this repo; see README).

Available pre-computed data:
  done/gen/nugget_evaluation/big/{cw_dataset}/*set_*.json  -- gen utility
  done/gen/posix/wt{YY}/{wt}_{qv}_{ans}_result.json        -- gen POSIX
  done/rag/posix/top_5/by_gpt_4o/{dir}/pairset_{N}.json    -- RAG POSIX
  done/retriever/posix/posix_retriever_top2_512_{ds}/...   -- retriever POSIX
  done/rag/metrics/rag/top_{k}/summary.json                -- RAG utility (aggregate)

Key notes from data exploration:
  - gen utility files: 'assign_set_*.json' (cw09_big_big) vs 'assigned_set_*.json' (rest)
  - RAG POSIX: always load from by_gpt_4o/ directory regardless of answer model
  - Some gen POSIX files are truncated at 1.5 MB (Google Drive limit); those skip
  - RAG/retriever per-file utility data lives on Google Drive; only aggregate summary local

Usage:
  python scripts/trec/trec_posix_summary.py              # full 100-topic run (cw09 + cw12)
  python scripts/trec/trec_posix_summary.py --subset 10  # first 10 topics of cw09 only
"""

import argparse
import json
import statistics
from pathlib import Path

BASE = Path(__file__).resolve().parents[2] / "data" / "trec_web"  # copy the TREC run outputs here (done/...)
DONE = BASE / "done"
TRUNC_SIZE = 1_572_864  # 1.5 MB — Google Drive truncation


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def safe_mean(vals):
    return statistics.mean(vals) if vals else float("nan")


def load_json(path):
    p = Path(path)
    if not p.exists() or p.stat().st_size == 0:
        return None
    if p.stat().st_size == TRUNC_SIZE:
        return None  # truncated
    return json.loads(p.read_text(encoding="utf-8"))


def fmt(v):
    return f"{v:.4f}" if v == v else "  n/a "


def row(label, vals, paper_ref="", truncated=False):
    if truncated:
        note = " [file truncated at 1.5MB — full data on Google Drive]"
        return f"  {label:<50} {note}"
    if not vals:
        return f"  {label:<50} [no data]"
    ref = f"  (paper≈{paper_ref})" if paper_ref else ""
    n = len(vals)
    m = safe_mean(vals)
    sd = statistics.stdev(vals) if n > 1 else 0.0
    return f"  {label:<50} mean={fmt(m)}  std={fmt(sd)}  n={n}{ref}"


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def load_gen_utility(cw_dataset, topic_ids=None):
    """Flat list of all_score values from nugget evaluation (big-model assignment)."""
    base = DONE / "gen" / "nugget_evaluation" / "big" / cw_dataset
    if not base.exists():
        return []
    scores = []
    for f in sorted(base.glob("*set_*.json")):
        if f.stat().st_size == 0:
            continue
        tid = int(f.stem.rsplit("_", 1)[-1])
        if topic_ids is not None and tid not in topic_ids:
            continue
        d = load_json(f)
        if d is None:
            continue
        scores.extend(e["metrics"]["all_score"] for e in d[1:] if "metrics" in e)
    return scores


def load_gen_posix(wt, qv, ans):
    """List of per-topic sen values, or None if file is truncated/missing."""
    p = DONE / "gen" / "posix" / wt / f"{wt}_{qv}_{ans}_result.json"
    if not p.exists():
        return None, False
    if p.stat().st_size == TRUNC_SIZE:
        return None, True   # truncated
    d = load_json(p)
    if d is None:
        return None, False
    return [ps["sen"] for ps in d["data"]], False


def load_rag_posix(cw_dataset):
    """
    Always uses by_gpt_4o scoring directory (matches paper's reported values).
    Returns list of sen values.
    """
    rank_num = "5"
    pset_dir = (DONE / "rag" / "posix" / "top_5" / "by_gpt_4o"
                / f"rag_posix_top{rank_num}_gpt_4o_{cw_dataset}")
    if not pset_dir.exists():
        return []
    vals = []
    for f in sorted(pset_dir.glob("pairset_*.json")):
        if f.stat().st_size > 0:
            d = load_json(f)
            if d:
                vals.append(d["sen"])
    return vals


def load_retriever_posix(cw_dataset):
    """Returns list of sen values."""
    pset_dir = DONE / "retriever" / "posix" / f"posix_retriever_top2_512_{cw_dataset}"
    if not pset_dir.exists():
        return []
    vals = []
    for f in sorted(pset_dir.glob("pairset_*.json")):
        if f.stat().st_size > 0:
            d = load_json(f)
            if d:
                vals.append(d["sen"])
    return vals


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(subset=None):
    print("=" * 76)
    print("Reproduction: 'The Same Song Sung Differently'")
    print("Key numbers from Figure 1 (utility) and Figure 2 (POSIX sensitivity)")
    print("=" * 76)

    cw09_ids = set(range(1, 51))
    cw12_ids = set(range(151, 201))

    if subset:
        cw09_ids = set(sorted(cw09_ids)[:subset])
        cw12_ids = set()
        print(f"\nSUBSET: topics {min(cw09_ids)}–{max(cw09_ids)} from cw09 only\n")
    else:
        print(f"\nFULL: 100 topics — cw09 (1–50) + cw12 (151–200)\n")

    configs = [
        # (paper panel label,    qv,     ans)
        ("Panel 1  QV=mini  Ans=mini", "mini", "mini"),
        ("Panel 2  QV=mini  Ans=big",  "mini", "big"),
        ("Panel 3  QV=big   Ans=mini", "big",  "mini"),
        ("Panel 4  QV=big   Ans=big",  "big",  "big"),
    ]

    for panel, qv, ans in configs:
        qv_label  = "gpt-4o-mini" if qv  == "mini" else "gpt-4o"
        ans_label = "gpt-4o-mini" if ans == "mini" else "gpt-4o"
        print("─" * 76)
        print(f"  {panel}   [{qv_label}  /  {ans_label}]")

        ds09 = f"cw09_{qv}_{ans}"
        ds12 = f"cw12_{qv}_{ans}"
        cws  = [(ds09, cw09_ids)] + ([(ds12, cw12_ids)] if cw12_ids else [])

        # ── Figure 1: Utility ─────────────────────────────────────────────
        gen_u = []
        for ds, ids in cws:
            gen_u.extend(load_gen_utility(ds, ids))
        rag_u = []
        for ds, _ in cws:
            rag_u.extend(load_rag_posix(ds))  # placeholder (rag utility not loaded here)

        print(f"\n  Figure 1 — Nugget Utility (all_score)")
        n_topics = len(gen_u) // 10 if gen_u else 0
        print(row(f"    Generation  ({n_topics} topics × 10 variants)", gen_u, "~0.35"))
        # RAG utility: aggregate only (per-file data on Google Drive)
        for rank in ["top_5"]:
            sp = DONE / "rag" / "metrics" / "rag" / rank / "summary.json"
            if sp.exists() and sp.stat().st_size > 0 and sp.stat().st_size != TRUNC_SIZE:
                gm = load_json(sp)["global_metrics"]
                print(f"    RAG {rank} — ALL configs aggregate"
                      f"                   all={fmt(gm['all_score'])}"
                      f"  (paper A≈0.28–0.30; per-file data on GDrive)")

        # ── Figure 2: POSIX ───────────────────────────────────────────────
        print(f"\n  Figure 2 — POSIX Sensitivity")

        # Gen POSIX
        gen_posix_vals, any_truncated = [], False
        for wt, (ds, _) in zip(["wt09", "wt12"] if not subset else ["wt09"],
                                cws):
            vals, truncated = load_gen_posix(wt, qv, ans)
            if truncated:
                any_truncated = True
            elif vals:
                gen_posix_vals.extend(vals)
        print(row(f"    Generation  ({len(gen_posix_vals)} topics)",
                  gen_posix_vals,
                  paper_ref="~0.52",
                  truncated=(any_truncated and not gen_posix_vals)))

        # RAG POSIX (top-5, by_gpt_4o scoring)
        rag_posix_vals = []
        for ds, _ in cws:
            rag_posix_vals.extend(load_rag_posix(ds))
        print(row(f"    RAG top-5   ({len(rag_posix_vals)} topics)", rag_posix_vals, "~1.97"))

        # Retriever POSIX
        ret_posix_vals = []
        for ds, _ in cws:
            ret_posix_vals.extend(load_retriever_posix(ds))
        print(row(f"    Retriever   ({len(ret_posix_vals)} topics)", ret_posix_vals, "~0.61"))

        print()

    # ── RAG utility aggregate summaries ──────────────────────────────────
    print("─" * 76)
    print("  RAG Utility Aggregate Summaries (pooled across all configs; GDrive has per-file)")
    for rank in ["top_2", "top_5", "top_10"]:
        p = DONE / "rag" / "metrics" / "rag" / rank / "summary.json"
        if p.exists() and p.stat().st_size > 0 and p.stat().st_size != TRUNC_SIZE:
            d = load_json(p)
            gm = d["global_metrics"]
            n  = d.get("records_processed", "?")
            print(f"  RAG {rank:<8} vital={fmt(gm['vital_score'])}  all={fmt(gm['all_score'])}"
                  f"  (n={n} variants)")

    print()
    print("─" * 76)
    print("  Paper reference (Figure 1 means, Panel 1: QV=mini, Ans=mini):")
    print("    Gen  A=0.35  F=0.35   |   RAG A=0.28  F=0.30   |   Ret A=0.08  F=0.10")
    print("  Paper reference (Figure 2 means, Panel 1: QV=mini, Ans=mini):")
    print("    Gen  A=0.52  F=0.49   |   RAG A=1.97  F=1.75   |   Ret A=0.61  F=0.57")
    print("=" * 76)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--subset", type=int, default=None,
                    help="Use only first N topics from cw09 (quick test)")
    args = ap.parse_args()
    run(subset=args.subset)
