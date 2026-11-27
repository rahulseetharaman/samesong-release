"""
Generate paper-style box plots and summary tables for the CODEC benchmark.
Mirrors Figures 1 & 2 from the SIGIR paper but uses CODEC domains
(economics, history, politics) instead of TREC query types (ambiguous, faceted).

Reports all 4 nugget score types:
  - all_score:          soft match, all nuggets (vital + okay)
  - vital_score:        soft match, vital nuggets only
  - strict_all_score:   strict match, all nuggets
  - strict_vital_score: strict match, vital nuggets only

Outputs:
  codec/plots/utility_boxplot_{score}.png  — Figure 1 analog per score type
  codec/plots/posix_boxplot.png            — Figure 2 analog (POSIX sensitivity)
  codec/RESULTS.md                         — Markdown report with all plots and tables
"""

import json
import os
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from scipy import stats

CODEC = Path(__file__).parent
METRICS = CODEC / "metrics"
POSIX_OUT = CODEC / "posix" / "out"
PAIRWISE_CODEC = CODEC / "pairwise"
PAIRWISE_CLUEWEB = CODEC / "pairwise_clueweb"
PAIRWISE_NUGGETIZED = CODEC / "pairwise_nuggetized"
PLOTS = CODEC / "plots"
PLOTS.mkdir(exist_ok=True)

DOMAINS = ["economics", "history", "politics"]
DOMAIN_ABBREV = {"economics": "Econ", "history": "Hist", "politics": "Pol"}

SCORE_TYPES = ["all_score", "vital_score", "strict_all_score", "strict_vital_score"]
SCORE_LABELS = {
    "all_score":          "All (soft)",
    "vital_score":        "Vital (soft)",
    "strict_all_score":   "All (strict)",
    "strict_vital_score": "Vital (strict)",
}

TOPIC_IDS = sorted([
    f.replace(".json", "")
    for f in os.listdir(CODEC / "queries" / "variants_mini")
    if f.endswith(".json")
])

TOPIC_DOMAIN = {tid: tid.rsplit("-", 1)[0] for tid in TOPIC_IDS}
TOPIC_INDEX = {tid: i for i, tid in enumerate(TOPIC_IDS)}

GEN_CONFIGS = ["mini_mini", "mini_big", "big_mini", "big_big"]
RET_CONFIGS = ["mini", "big"]

PANEL_LABELS = {
    "mini_mini": "QV: GPT-4o-mini\nAns: GPT-4o-mini",
    "mini_big":  "QV: GPT-4o-mini\nAns: GPT-4o",
    "big_mini":  "QV: GPT-4o\nAns: GPT-4o-mini",
    "big_big":   "QV: GPT-4o\nAns: GPT-4o",
}

DOMAIN_COLORS = {
    "economics": "#4C72B0",
    "history":   "#DD8452",
    "politics":  "#55A868",
}


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def _load_metrics_dir(base, score_key):
    if not base.exists():
        return {}
    scores_by_topic = defaultdict(list)
    for f in sorted(base.glob("assigned_*.json")):
        tid = f.stem.replace("assigned_", "")
        d = json.loads(f.read_text())
        for entry in d[1:]:
            if "metrics" in entry:
                scores_by_topic[tid].append(entry["metrics"][score_key])
    return scores_by_topic


def load_utility(paradigm, config, score_key="all_score"):
    if paradigm == "ret":
        base = METRICS / "ret" / config / "ret" / config
    else:
        base = METRICS / paradigm / config / paradigm / config
    return _load_metrics_dir(base, score_key)


def load_posix(paradigm, config):
    base = POSIX_OUT / paradigm / config
    if not base.exists():
        return {}
    vals = {}
    for f in sorted(base.glob("pairset_*.json")):
        idx = int(f.stem.split("_")[1])
        d = json.loads(f.read_text())
        tid = TOPIC_IDS[idx] if idx < len(TOPIC_IDS) else f"unknown_{idx}"
        vals[tid] = d["sen"]
    return vals


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def flat_values(scores_by_topic):
    return [v for vals in scores_by_topic.values() for v in vals]


def domain_values(scores_by_topic, domain):
    return [v for tid, vals in scores_by_topic.items()
            if TOPIC_DOMAIN.get(tid) == domain for v in vals]


def domain_posix(posix_by_topic, domain):
    return [v for tid, v in posix_by_topic.items() if TOPIC_DOMAIN.get(tid) == domain]


def safe_mean(vals):
    if isinstance(vals, np.ndarray):
        return float(np.nanmean(vals)) if len(vals) > 0 else float("nan")
    return statistics.mean(vals) if vals else float("nan")


def safe_std(vals):
    if isinstance(vals, np.ndarray):
        return float(np.nanstd(vals, ddof=1)) if len(vals) > 1 else 0.0
    return statistics.stdev(vals) if len(vals) > 1 else 0.0


def safe_median(vals):
    if isinstance(vals, np.ndarray):
        return float(np.nanmedian(vals)) if len(vals) > 0 else float("nan")
    return statistics.median(vals) if vals else float("nan")


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def make_utility_boxplot(score_key="all_score"):
    label = SCORE_LABELS[score_key]
    fig, axes = plt.subplots(1, 4, figsize=(20, 5), sharey=True)
    fig.suptitle(f"Distribution of Nugget-Based Utility — {label} (CODEC)",
                 fontsize=14, fontweight="bold", y=1.02)

    for ax_idx, config in enumerate(GEN_CONFIGS):
        ax = axes[ax_idx]
        ret_config = config.split("_")[0]

        gen_data = load_utility("gen", config, score_key)
        rag_data = load_utility("rag", config, score_key)
        ret_data = load_utility("ret", ret_config, score_key)

        positions = []
        box_data = []
        colors = []
        pos = 0

        for _, data in [("Generation", gen_data), ("RAG", rag_data), ("Retrieval", ret_data)]:
            for domain in DOMAINS:
                vals = domain_values(data, domain)
                box_data.append(vals if vals else [0])
                positions.append(pos)
                colors.append(DOMAIN_COLORS[domain])
                pos += 1
            pos += 0.5

        bp = ax.boxplot(box_data, positions=positions, widths=0.7, patch_artist=True,
                       showmeans=True, meanprops=dict(marker='D', markerfacecolor='red',
                       markeredgecolor='red', markersize=4),
                       medianprops=dict(color='black', linewidth=1.5),
                       whiskerprops=dict(linewidth=1),
                       flierprops=dict(marker='o', markersize=3, alpha=0.5))

        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)

        group_centers = []
        for i in range(3):
            start = i * 3 + i * 0.5
            group_centers.append(start + 1)

        ax.set_xticks(group_centers)
        ax.set_xticklabels(["Generation", "RAG", "Retrieval"], fontsize=9)
        ax.set_title(PANEL_LABELS[config], fontsize=10)
        if ax_idx == 0:
            ax.set_ylabel(f"Nugget-based Utility ({score_key})", fontsize=10)

        for i in range(3):
            start = i * 3 + i * 0.5
            for j, domain in enumerate(DOMAINS):
                vals = box_data[i * 3 + j]
                mean_val = safe_mean(vals) if vals != [0] else 0
                ax.text(start + j, ax.get_ylim()[1] * 0.02, f"{mean_val:.2f}",
                       ha='center', va='bottom', fontsize=6, color='red')

    legend_patches = [mpatches.Patch(color=DOMAIN_COLORS[d], alpha=0.7, label=d.capitalize())
                     for d in DOMAINS]
    fig.legend(handles=legend_patches, loc='upper center', ncol=3, fontsize=10,
              bbox_to_anchor=(0.5, 1.0))

    plt.tight_layout()
    out = PLOTS / f"utility_boxplot_{score_key}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def make_posix_boxplot():
    configs = ["big_mini", "big_big", "mini_big", "mini_mini"]
    panel_labels = {
        "big_mini":  "QV: Large, Answer: Small",
        "big_big":   "QV: Large, Answer: Large",
        "mini_big":  "QV: Small, Answer: Large",
        "mini_mini": "QV: Small, Answer: Small",
    }
    gpt_color = "#4C72B0"
    qwen_color = "#DD8452"

    fig, axes = plt.subplots(1, 4, figsize=(20, 5), sharey=True)

    for ax_idx, config in enumerate(configs):
        ax = axes[ax_idx]
        ret_config = config.split("_")[0]

        positions = []
        box_data = []
        colors = []
        pos = 0

        for paradigm_key in ["gen", "rag", "ret"]:
            if paradigm_key == "ret":
                gpt_data = load_posix("ret", ret_config)
                qwen_data = load_posix("ret", f"qwen_{ret_config}")
            else:
                gpt_data = load_posix(paradigm_key, config)
                qwen_data = load_posix(paradigm_key, f"qwen_{config}")

            gpt_vals = list(gpt_data.values()) if gpt_data else [0]
            qwen_vals = list(qwen_data.values()) if qwen_data else [0]

            box_data.append(gpt_vals)
            positions.append(pos)
            colors.append(gpt_color)
            pos += 1

            box_data.append(qwen_vals)
            positions.append(pos)
            colors.append(qwen_color)
            pos += 1.5

        ax.set_yscale('symlog', linthresh=1.0, linscale=0.6)
        ax.set_ylim(-0.05, 12)
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1, 2, 3, 4, 6, 8, 10])
        ax.set_yticklabels(['0', '0.2', '0.4', '0.6', '0.8',
                            '1', '2', '3', '4', '6', '8', '10'], fontsize=16)

        bp = ax.boxplot(box_data, positions=positions, widths=0.7, patch_artist=True,
                       showmeans=True, meanprops=dict(marker='D', markerfacecolor='red',
                       markeredgecolor='red', markersize=4),
                       medianprops=dict(color='black', linewidth=1.5),
                       whiskerprops=dict(linewidth=1),
                       flierprops=dict(marker='o', markersize=3, alpha=0.5))

        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)

        group_centers = [(positions[i * 2] + positions[i * 2 + 1]) / 2
                         for i in range(3)]
        ax.set_xticks(group_centers)
        ax.set_xticklabels(["Generation", "RAG", "Retrieval"], fontsize=22)
        ax.set_title(panel_labels[config], fontsize=22)
        if ax_idx == 0:
            ax.set_ylabel("POSIX Sensitivity", fontsize=18)
        ax.grid(axis='y', alpha=0.25, linewidth=0.5)

        for idx, p in enumerate(positions):
            vals = box_data[idx]
            mean_val = safe_mean(vals) if vals != [0] else 0
            cap_y = bp['caps'][idx * 2 + 1].get_ydata()[0]
            ax.text(p, cap_y, f"{mean_val:.2f}",
                   ha='center', va='bottom', fontsize=14, color='black',
                   bbox=dict(boxstyle='round,pad=0.12', facecolor='white',
                             edgecolor='none', alpha=0.7))

    legend_patches = [
        mpatches.Patch(color=gpt_color, alpha=0.7, label="GPT (4o / 4o-mini)"),
        mpatches.Patch(color=qwen_color, alpha=0.7, label="Qwen (32B / 8B)"),
    ]
    fig.legend(handles=legend_patches, loc='upper center', ncol=2, fontsize=22,
              bbox_to_anchor=(0.5, -0.02))

    plt.tight_layout()
    fig.savefig(PLOTS / "posix_boxplot.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {PLOTS / 'posix_boxplot.png'}")


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

def build_utility_table(score_key="all_score"):
    rows = []
    for config in GEN_CONFIGS:
        ret_config = config.split("_")[0]
        gen_data = load_utility("gen", config, score_key)
        rag_data = load_utility("rag", config, score_key)
        ret_data = load_utility("ret", ret_config, score_key)

        qv = "GPT-4o" if config.startswith("big") else "GPT-4o-mini"
        ans = "GPT-4o" if config.endswith("big") else "GPT-4o-mini"

        for paradigm, data in [("Generation", gen_data), ("RAG", rag_data), ("Retrieval", ret_data)]:
            all_vals = flat_values(data)
            row = {
                "QV Model": qv, "Ans Model": ans, "Paradigm": paradigm,
                "Mean": safe_mean(all_vals), "Std": safe_std(all_vals),
                "Median": safe_median(all_vals), "N": len(all_vals),
            }
            for domain in DOMAINS:
                dv = domain_values(data, domain)
                row[f"{domain.capitalize()} Mean"] = safe_mean(dv)
            rows.append(row)
    return pd.DataFrame(rows)


def build_posix_table():
    rows = []
    for config in GEN_CONFIGS:
        ret_config = config.split("_")[0]
        gen_posix = load_posix("gen", config)
        rag_posix = load_posix("rag", config)
        ret_posix = load_posix("ret", ret_config)

        qv = "GPT-4o" if config.startswith("big") else "GPT-4o-mini"
        ans = "GPT-4o" if config.endswith("big") else "GPT-4o-mini"

        for paradigm, data in [("Generation", gen_posix), ("RAG", rag_posix), ("Retrieval", ret_posix)]:
            all_vals = list(data.values())
            row = {
                "QV Model": qv, "Ans Model": ans, "Paradigm": paradigm,
                "Mean": safe_mean(all_vals), "Std": safe_std(all_vals),
                "Median": safe_median(all_vals), "N": len(all_vals),
            }
            for domain in DOMAINS:
                dv = domain_posix(data, domain)
                row[f"{domain.capitalize()} Mean"] = safe_mean(dv)
            rows.append(row)
    return pd.DataFrame(rows)


def build_all_scores_comparison():
    """One row per (config, paradigm) with all 4 score means side by side."""
    rows = []
    for config in GEN_CONFIGS:
        ret_config = config.split("_")[0]
        qv = "GPT-4o" if config.startswith("big") else "GPT-4o-mini"
        ans = "GPT-4o" if config.endswith("big") else "GPT-4o-mini"

        for paradigm_name, paradigm_key, cfg in [
            ("Generation", "gen", config),
            ("RAG", "rag", config),
            ("Retrieval", "ret", ret_config),
        ]:
            row = {"QV Model": qv, "Ans Model": ans, "Paradigm": paradigm_name}
            for sk in SCORE_TYPES:
                data = load_utility(paradigm_key, cfg, sk)
                vals = flat_values(data)
                row[SCORE_LABELS[sk]] = safe_mean(vals)
            rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Statistical tests
# ---------------------------------------------------------------------------

def _topic_means(paradigm, config, score_key="all_score"):
    """Return {topic_id: mean_score} averaged over query variants per topic."""
    raw = load_utility(paradigm, config, score_key)
    return {tid: safe_mean(vals) for tid, vals in raw.items()}


def _aligned_vectors(*dicts):
    """Given dicts with overlapping keys, return aligned numpy arrays."""
    common = sorted(set.intersection(*(set(d) for d in dicts)))
    return [np.array([d[k] for k in common]) for d in dicts], common


def _rank_biserial(w_statistic, n):
    """Rank-biserial correlation for Wilcoxon signed-rank: r = 1 - (2W)/(n(n+1)/2)."""
    t_max = n * (n + 1) / 2
    return abs(1 - (2 * w_statistic) / t_max)


def _sig_label(p):
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def paradigm_stat_tests(score_key="all_score"):
    """Compare Gen vs RAG vs Retrieval using per-topic mean utility (paired).

    Returns a dict with 'friedman' result and 'pairwise' Wilcoxon results
    (Bonferroni-corrected).
    """
    results = {}
    for config in GEN_CONFIGS:
        ret_config = config.split("_")[0]
        gen = _topic_means("gen", config, score_key)
        rag = _topic_means("rag", config, score_key)
        ret = _topic_means("ret", ret_config, score_key)

        (gen_v, rag_v, ret_v), topics = _aligned_vectors(gen, rag, ret)

        friedman = stats.friedmanchisquare(gen_v, rag_v, ret_v)

        pairs = [("Gen", "RAG", gen_v, rag_v),
                 ("Gen", "Ret", gen_v, ret_v),
                 ("RAG", "Ret", rag_v, ret_v)]
        pairwise = []
        for name_a, name_b, a, b in pairs:
            w = stats.wilcoxon(a, b, alternative="two-sided")
            p_corrected = min(w.pvalue * 3, 1.0)  # Bonferroni k=3
            r = _rank_biserial(w.statistic, len(topics))
            pairwise.append({
                "pair": f"{name_a} vs {name_b}",
                "statistic": w.statistic,
                "p_raw": w.pvalue,
                "p_corrected": p_corrected,
                "effect_size_r": r,
                "sig": _sig_label(p_corrected),
                "mean_a": float(np.mean(a)),
                "mean_b": float(np.mean(b)),
            })

        results[config] = {
            "friedman_stat": friedman.statistic,
            "friedman_p": friedman.pvalue,
            "friedman_sig": _sig_label(friedman.pvalue),
            "n_topics": len(topics),
            "pairwise": pairwise,
        }
    return results


def paradigm_posix_stat_tests():
    """Compare POSIX sensitivity across paradigms (paired Friedman + Wilcoxon)."""
    results = {}
    for config in GEN_CONFIGS:
        ret_config = config.split("_")[0]
        gen = load_posix("gen", config)
        rag = load_posix("rag", config)
        ret = load_posix("ret", ret_config)

        (gen_v, rag_v, ret_v), topics = _aligned_vectors(gen, rag, ret)

        friedman = stats.friedmanchisquare(gen_v, rag_v, ret_v)

        pairs = [("Gen", "RAG", gen_v, rag_v),
                 ("Gen", "Ret", gen_v, ret_v),
                 ("RAG", "Ret", rag_v, ret_v)]
        pairwise = []
        for name_a, name_b, a, b in pairs:
            w = stats.wilcoxon(a, b, alternative="two-sided")
            p_corrected = min(w.pvalue * 3, 1.0)
            r = _rank_biserial(w.statistic, len(topics))
            pairwise.append({
                "pair": f"{name_a} vs {name_b}",
                "statistic": w.statistic,
                "p_raw": w.pvalue,
                "p_corrected": p_corrected,
                "effect_size_r": r,
                "sig": _sig_label(p_corrected),
                "mean_a": float(np.mean(a)),
                "mean_b": float(np.mean(b)),
            })

        results[config] = {
            "friedman_stat": friedman.statistic,
            "friedman_p": friedman.pvalue,
            "friedman_sig": _sig_label(friedman.pvalue),
            "n_topics": len(topics),
            "pairwise": pairwise,
        }
    return results


def model_config_stat_tests(score_key="all_score"):
    """Test QV model effect and Answer model effect on utility (paired Wilcoxon).

    QV effect:  mini_X vs big_X  (holding answer model fixed)
    Ans effect: X_mini vs X_big  (holding QV model fixed)
    """
    results = {"qv_effect": {}, "ans_effect": {}}

    for paradigm_name, paradigm_key in [("Generation", "gen"), ("RAG", "rag"), ("Retrieval", "ret")]:
        # QV effect: compare mini_mini vs big_mini, and mini_big vs big_big
        qv_pairs = [("mini_mini", "big_mini"), ("mini_big", "big_big")]
        if paradigm_key == "ret":
            qv_pairs = [("mini", "big")]

        qv_tests = []
        for cfg_a, cfg_b in qv_pairs:
            a = _topic_means(paradigm_key, cfg_a, score_key)
            b = _topic_means(paradigm_key, cfg_b, score_key)
            (a_v, b_v), topics = _aligned_vectors(a, b)
            w = stats.wilcoxon(a_v, b_v, alternative="two-sided")
            n_comparisons = len(qv_pairs)
            p_corrected = min(w.pvalue * n_comparisons, 1.0)
            r = _rank_biserial(w.statistic, len(topics))
            qv_tests.append({
                "config_a": cfg_a, "config_b": cfg_b,
                "mean_a": float(np.mean(a_v)), "mean_b": float(np.mean(b_v)),
                "statistic": w.statistic,
                "p_raw": w.pvalue,
                "p_corrected": p_corrected,
                "effect_size_r": r,
                "sig": _sig_label(p_corrected),
                "n_topics": len(topics),
            })
        results["qv_effect"][paradigm_name] = qv_tests

        # Ans effect: compare mini_mini vs mini_big, and big_mini vs big_big
        if paradigm_key == "ret":
            results["ans_effect"][paradigm_name] = []
            continue

        ans_pairs = [("mini_mini", "mini_big"), ("big_mini", "big_big")]
        ans_tests = []
        for cfg_a, cfg_b in ans_pairs:
            a = _topic_means(paradigm_key, cfg_a, score_key)
            b = _topic_means(paradigm_key, cfg_b, score_key)
            (a_v, b_v), topics = _aligned_vectors(a, b)
            w = stats.wilcoxon(a_v, b_v, alternative="two-sided")
            p_corrected = min(w.pvalue * len(ans_pairs), 1.0)
            r = _rank_biserial(w.statistic, len(topics))
            ans_tests.append({
                "config_a": cfg_a, "config_b": cfg_b,
                "mean_a": float(np.mean(a_v)), "mean_b": float(np.mean(b_v)),
                "statistic": w.statistic,
                "p_raw": w.pvalue,
                "p_corrected": p_corrected,
                "effect_size_r": r,
                "sig": _sig_label(p_corrected),
                "n_topics": len(topics),
            })
        results["ans_effect"][paradigm_name] = ans_tests

    return results


def model_config_posix_stat_tests():
    """Test QV and Answer model effect on POSIX sensitivity (paired Wilcoxon)."""
    results = {"qv_effect": {}, "ans_effect": {}}

    for paradigm_name, paradigm_key in [("Generation", "gen"), ("RAG", "rag"), ("Retrieval", "ret")]:
        qv_pairs = [("mini_mini", "big_mini"), ("mini_big", "big_big")]
        if paradigm_key == "ret":
            qv_pairs = [("mini", "big")]

        qv_tests = []
        for cfg_a, cfg_b in qv_pairs:
            a = load_posix(paradigm_key, cfg_a)
            b = load_posix(paradigm_key, cfg_b)
            (a_v, b_v), topics = _aligned_vectors(a, b)
            w = stats.wilcoxon(a_v, b_v, alternative="two-sided")
            n_comparisons = len(qv_pairs)
            p_corrected = min(w.pvalue * n_comparisons, 1.0)
            r = _rank_biserial(w.statistic, len(topics))
            qv_tests.append({
                "config_a": cfg_a, "config_b": cfg_b,
                "mean_a": float(np.mean(a_v)), "mean_b": float(np.mean(b_v)),
                "statistic": w.statistic,
                "p_raw": w.pvalue,
                "p_corrected": p_corrected,
                "effect_size_r": r,
                "sig": _sig_label(p_corrected),
                "n_topics": len(topics),
            })
        results["qv_effect"][paradigm_name] = qv_tests

        if paradigm_key == "ret":
            results["ans_effect"][paradigm_name] = []
            continue

        ans_pairs = [("mini_mini", "mini_big"), ("big_mini", "big_big")]
        ans_tests = []
        for cfg_a, cfg_b in ans_pairs:
            a = load_posix(paradigm_key, cfg_a)
            b = load_posix(paradigm_key, cfg_b)
            (a_v, b_v), topics = _aligned_vectors(a, b)
            w = stats.wilcoxon(a_v, b_v, alternative="two-sided")
            p_corrected = min(w.pvalue * len(ans_pairs), 1.0)
            r = _rank_biserial(w.statistic, len(topics))
            ans_tests.append({
                "config_a": cfg_a, "config_b": cfg_b,
                "mean_a": float(np.mean(a_v)), "mean_b": float(np.mean(b_v)),
                "statistic": w.statistic,
                "p_raw": w.pvalue,
                "p_corrected": p_corrected,
                "effect_size_r": r,
                "sig": _sig_label(p_corrected),
                "n_topics": len(topics),
            })
        results["ans_effect"][paradigm_name] = ans_tests

    return results


def _load_pairwise_topic_win_rates(base_dir, config):
    """Load pairwise results and compute per-topic Borda win rates for each paradigm.

    Returns {topic_id: {paradigm: win_rate}} where win_rate is in [0, 1].
    """
    config_dir = base_dir / config
    if not config_dir.exists():
        return {}

    paradigms = ["gen", "rag", "ret"]
    pairs = [("gen", "rag"), ("gen", "ret"), ("rag", "ret")]
    topic_rates = {}

    for f in sorted(config_dir.glob("*.json")):
        if f.name == "summary.json":
            continue
        d = json.loads(f.read_text())
        tid = d.get("topic_id", f.stem)
        h2h = d.get("head_to_head", {})

        borda = defaultdict(float)
        total = defaultdict(int)
        for pa, pb in pairs:
            key = f"{pa}_vs_{pb}"
            if key not in h2h:
                continue
            rec = h2h[key]
            n = rec["wins_a"] + rec["wins_b"] + rec["ties"]
            borda[pa] += rec["wins_a"] + 0.5 * rec["ties"]
            borda[pb] += rec["wins_b"] + 0.5 * rec["ties"]
            total[pa] += n
            total[pb] += n

        topic_rates[tid] = {
            p: borda[p] / max(1, total[p]) if total[p] > 0 else 0.5
            for p in paradigms
        }
    return topic_rates


def pairwise_paradigm_stat_tests(base_dir, configs):
    """Friedman + pairwise Wilcoxon on per-topic Borda win rates across paradigms."""
    results = {}
    for config in configs:
        topic_rates = _load_pairwise_topic_win_rates(base_dir, config)
        if not topic_rates:
            continue

        topics = sorted(topic_rates)
        gen_v = np.array([topic_rates[t]["gen"] for t in topics])
        rag_v = np.array([topic_rates[t]["rag"] for t in topics])
        ret_v = np.array([topic_rates[t]["ret"] for t in topics])

        friedman = stats.friedmanchisquare(gen_v, rag_v, ret_v)

        pairs = [("Gen", "RAG", gen_v, rag_v),
                 ("Gen", "Ret", gen_v, ret_v),
                 ("RAG", "Ret", rag_v, ret_v)]
        pairwise = []
        for name_a, name_b, a, b in pairs:
            w = stats.wilcoxon(a, b, alternative="two-sided")
            p_corrected = min(w.pvalue * 3, 1.0)
            r = _rank_biserial(w.statistic, len(topics))
            pairwise.append({
                "pair": f"{name_a} vs {name_b}",
                "statistic": w.statistic,
                "p_raw": w.pvalue,
                "p_corrected": p_corrected,
                "effect_size_r": r,
                "sig": _sig_label(p_corrected),
                "mean_a": float(np.mean(a)),
                "mean_b": float(np.mean(b)),
            })

        results[config] = {
            "friedman_stat": friedman.statistic,
            "friedman_p": friedman.pvalue,
            "friedman_sig": _sig_label(friedman.pvalue),
            "n_topics": len(topics),
            "pairwise": pairwise,
        }
    return results


def _build_qv_ans_pairs(configs):
    """Identify QV-effect and Ans-effect config pairs from a list of config names.

    Handles plain (mini_mini), prefixed (cw09_mini_mini, dense_mini_mini),
    and multi-word prefixed (qwen_nothink_mini_mini) config names.
    """
    has_cw = any(c.startswith("cw") for c in configs)
    if has_cw:
        datasets = sorted(set(c.split("_")[0] for c in configs))
        qv_pairs, ans_pairs = [], []
        for ds in datasets:
            qv_pairs.append((f"{ds}_mini_mini", f"{ds}_big_mini"))
            qv_pairs.append((f"{ds}_mini_big", f"{ds}_big_big"))
            ans_pairs.append((f"{ds}_mini_mini", f"{ds}_mini_big"))
            ans_pairs.append((f"{ds}_big_mini", f"{ds}_big_big"))
        return qv_pairs, ans_pairs

    config_set = set(configs)
    known_suffixes = {"mini_mini", "mini_big", "big_mini", "big_big"}
    prefixes = set()
    for c in configs:
        for s in known_suffixes:
            if c == s or c.endswith("_" + s):
                pfx = c[: -len(s)].rstrip("_") if c != s else ""
                prefixes.add(pfx)

    qv_pairs, ans_pairs = [], []
    for pfx in sorted(prefixes):
        p = (pfx + "_") if pfx else ""
        qv_pairs.append((f"{p}mini_mini", f"{p}big_mini"))
        qv_pairs.append((f"{p}mini_big", f"{p}big_big"))
        ans_pairs.append((f"{p}mini_mini", f"{p}mini_big"))
        ans_pairs.append((f"{p}big_mini", f"{p}big_big"))

    qv_pairs = [(a, b) for a, b in qv_pairs if a in config_set and b in config_set]
    ans_pairs = [(a, b) for a, b in ans_pairs if a in config_set and b in config_set]
    return qv_pairs, ans_pairs


def pairwise_model_config_stat_tests(base_dir, configs):
    """Wilcoxon tests for QV and Answer model effects on pairwise win rates.

    For each paradigm, compares per-topic Borda win rates between model configs.
    """
    results = {"qv_effect": {}, "ans_effect": {}}

    qv_pairs, ans_pairs = _build_qv_ans_pairs(configs)

    for paradigm in ["gen", "rag", "ret"]:
        paradigm_label = {"gen": "Generation", "rag": "RAG", "ret": "Retrieval"}[paradigm]

        qv_tests = []
        for cfg_a, cfg_b in qv_pairs:
            rates_a = _load_pairwise_topic_win_rates(base_dir, cfg_a)
            rates_b = _load_pairwise_topic_win_rates(base_dir, cfg_b)
            if not rates_a or not rates_b:
                continue
            common = sorted(set(rates_a) & set(rates_b))
            if len(common) < 5:
                continue
            a_v = np.array([rates_a[t][paradigm] for t in common])
            b_v = np.array([rates_b[t][paradigm] for t in common])
            w = stats.wilcoxon(a_v, b_v, alternative="two-sided")
            n_comparisons = len(qv_pairs)
            p_corrected = min(w.pvalue * n_comparisons, 1.0)
            r = _rank_biserial(w.statistic, len(common))
            qv_tests.append({
                "config_a": cfg_a, "config_b": cfg_b,
                "mean_a": float(np.mean(a_v)), "mean_b": float(np.mean(b_v)),
                "statistic": w.statistic,
                "p_raw": w.pvalue,
                "p_corrected": p_corrected,
                "effect_size_r": r,
                "sig": _sig_label(p_corrected),
                "n_topics": len(common),
            })
        results["qv_effect"][paradigm_label] = qv_tests

        ans_tests = []
        for cfg_a, cfg_b in ans_pairs:
            rates_a = _load_pairwise_topic_win_rates(base_dir, cfg_a)
            rates_b = _load_pairwise_topic_win_rates(base_dir, cfg_b)
            if not rates_a or not rates_b:
                continue
            common = sorted(set(rates_a) & set(rates_b))
            if len(common) < 5:
                continue
            a_v = np.array([rates_a[t][paradigm] for t in common])
            b_v = np.array([rates_b[t][paradigm] for t in common])
            w = stats.wilcoxon(a_v, b_v, alternative="two-sided")
            p_corrected = min(w.pvalue * len(ans_pairs), 1.0)
            r = _rank_biserial(w.statistic, len(common))
            ans_tests.append({
                "config_a": cfg_a, "config_b": cfg_b,
                "mean_a": float(np.mean(a_v)), "mean_b": float(np.mean(b_v)),
                "statistic": w.statistic,
                "p_raw": w.pvalue,
                "p_corrected": p_corrected,
                "effect_size_r": r,
                "sig": _sig_label(p_corrected),
                "n_topics": len(common),
            })
        results["ans_effect"][paradigm_label] = ans_tests

    return results


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------

def fmt(v, digits=4):
    if v != v:
        return "—"
    return f"{v:.{digits}f}"


def df_to_md_table(df, float_fmt=4):
    lines = []
    headers = list(df.columns)
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for _, row in df.iterrows():
        cells = []
        for h in headers:
            v = row[h]
            if isinstance(v, float):
                cells.append(fmt(v, float_fmt))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _format_stat_posix_section(posix_tests, model_posix_tests):
    """Format POSIX stat tests as markdown (paradigm + model config)."""
    lines = []
    lines.append("## Statistical Tests: POSIX Sensitivity")
    lines.append("")
    lines.append("Per-topic POSIX scores used as paired observations (N=42). Friedman test for")
    lines.append("3-group paradigm comparison; Wilcoxon signed-rank with Bonferroni correction.")
    lines.append("Effect size: rank-biserial r.")
    lines.append("")
    lines.append("Significance: \\*\\*\\* p<0.001, \\*\\* p<0.01, \\* p<0.05, ns = not significant.")
    lines.append("")

    lines.append("### Paradigm Differences")
    lines.append("")
    for config in GEN_CONFIGS:
        res = posix_tests[config]
        lines.append(f"**{PANEL_LABELS[config].replace(chr(10), ', ')}** "
                     f"(N={res['n_topics']})")
        lines.append("")
        lines.append(f"Friedman χ²={res['friedman_stat']:.2f}, "
                     f"p={res['friedman_p']:.4g} {res['friedman_sig']}")
        lines.append("")
        lines.append("| Comparison | Mean A | Mean B | W | p (corrected) | r | Sig |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for pw in res["pairwise"]:
            lines.append(f"| {pw['pair']} | {pw['mean_a']:.4f} | {pw['mean_b']:.4f} "
                        f"| {pw['statistic']:.1f} | {pw['p_corrected']:.4g} "
                        f"| {pw['effect_size_r']:.3f} | {pw['sig']} |")
        lines.append("")

    lines.append("### QV Model Effect (mini → big)")
    lines.append("")
    lines.append("| Paradigm | Config A | Config B | Mean A | Mean B | W | p (corrected) | r | Sig |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for paradigm_name in ["Generation", "RAG", "Retrieval"]:
        for t in model_posix_tests["qv_effect"][paradigm_name]:
            lines.append(
                f"| {paradigm_name} | {t['config_a']} | {t['config_b']} "
                f"| {t['mean_a']:.4f} | {t['mean_b']:.4f} "
                f"| {t['statistic']:.1f} | {t['p_corrected']:.4g} "
                f"| {t['effect_size_r']:.3f} | {t['sig']} |"
            )
    lines.append("")

    lines.append("### Answer Model Effect (mini → big)")
    lines.append("")
    lines.append("| Paradigm | Config A | Config B | Mean A | Mean B | W | p (corrected) | r | Sig |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for paradigm_name in ["Generation", "RAG", "Retrieval"]:
        for t in model_posix_tests["ans_effect"][paradigm_name]:
            lines.append(
                f"| {paradigm_name} | {t['config_a']} | {t['config_b']} "
                f"| {t['mean_a']:.4f} | {t['mean_b']:.4f} "
                f"| {t['statistic']:.1f} | {t['p_corrected']:.4g} "
                f"| {t['effect_size_r']:.3f} | {t['sig']} |"
            )
        if not model_posix_tests["ans_effect"][paradigm_name]:
            lines.append(f"| {paradigm_name} | — | — | — | — | — | — | — | N/A (no answer model variation) |")
    lines.append("")

    return lines


def _format_pairwise_stat_section(label, paradigm_tests, model_tests, config_labels):
    """Format pairwise preference stat tests as markdown."""
    lines = []
    lines.append(f"## Statistical Tests: {label} Pairwise Preferences")
    lines.append("")
    lines.append("Per-topic Borda win rates (from LLM-judged pairwise comparisons) are used as")
    lines.append("paired observations. Friedman test for 3-group comparison; pairwise Wilcoxon")
    lines.append("signed-rank with Bonferroni correction (k=3). Effect size: rank-biserial r.")
    lines.append("")
    lines.append("Significance: \\*\\*\\* p<0.001, \\*\\* p<0.01, \\* p<0.05, ns = not significant.")
    lines.append("")

    lines.append("### Paradigm Differences")
    lines.append("")
    for config, res in paradigm_tests.items():
        cl = config_labels.get(config, config)
        lines.append(f"**{cl}** (N={res['n_topics']})")
        lines.append("")
        lines.append(f"Friedman χ²={res['friedman_stat']:.2f}, "
                     f"p={res['friedman_p']:.4g} {res['friedman_sig']}")
        lines.append("")
        lines.append("| Comparison | Mean A | Mean B | W | p (corrected) | r | Sig |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for pw in res["pairwise"]:
            lines.append(f"| {pw['pair']} | {pw['mean_a']:.4f} | {pw['mean_b']:.4f} "
                        f"| {pw['statistic']:.1f} | {pw['p_corrected']:.4g} "
                        f"| {pw['effect_size_r']:.3f} | {pw['sig']} |")
        lines.append("")

    lines.append("### QV Model Effect (mini → big)")
    lines.append("")
    lines.append("| Paradigm | Config A | Config B | Mean A | Mean B | W | p (corrected) | r | Sig |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for paradigm_name in ["Generation", "RAG", "Retrieval"]:
        for t in model_tests["qv_effect"].get(paradigm_name, []):
            lines.append(
                f"| {paradigm_name} | {t['config_a']} | {t['config_b']} "
                f"| {t['mean_a']:.4f} | {t['mean_b']:.4f} "
                f"| {t['statistic']:.1f} | {t['p_corrected']:.4g} "
                f"| {t['effect_size_r']:.3f} | {t['sig']} |"
            )
    lines.append("")

    lines.append("### Answer Model Effect (mini → big)")
    lines.append("")
    lines.append("| Paradigm | Config A | Config B | Mean A | Mean B | W | p (corrected) | r | Sig |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for paradigm_name in ["Generation", "RAG", "Retrieval"]:
        for t in model_tests["ans_effect"].get(paradigm_name, []):
            lines.append(
                f"| {paradigm_name} | {t['config_a']} | {t['config_b']} "
                f"| {t['mean_a']:.4f} | {t['mean_b']:.4f} "
                f"| {t['statistic']:.1f} | {t['p_corrected']:.4g} "
                f"| {t['effect_size_r']:.3f} | {t['sig']} |"
            )
    lines.append("")

    return lines


def generate_md_report(util_dfs, posix_df, comparison_df,
                       paradigm_posix_tests=None, model_posix_tests=None,
                       pairwise_sections=None, corr_df=None):
    lines = []
    lines.append("# CODEC Benchmark Results")
    lines.append("")
    lines.append("Reproducing the analysis from *The Same Song Sung Differently* (SIGIR 2026)")
    lines.append("on the CODEC dataset (42 topics across 3 domains: economics, history, politics).")
    lines.append("")
    lines.append("## Setup")
    lines.append("")
    lines.append("- **Dataset:** CODEC (42 topics, 14 per domain)")
    lines.append("- **Domains:** Economics, History, Politics")
    lines.append("- **Paradigms:** Direct Generation, RAG (top-5 BM25), Retrieval (top-5 BM25)")
    lines.append("- **QV Generators:** GPT-4o-mini, GPT-4o")
    lines.append("- **Answer Generators:** GPT-4o-mini, GPT-4o")
    lines.append("- **Sensitivity:** POSIX (log-likelihood-based sensitivity index)")
    lines.append("")
    lines.append("### Nugget Score Types")
    lines.append("")
    lines.append("Each nugget is labeled VITAL or OKAY. Each system output is scored 4 ways:")
    lines.append("")
    lines.append("| Score | Nugget subset | Match type |")
    lines.append("| --- | --- | --- |")
    lines.append("| `all_score` | All (vital + okay) | Soft (partial credit) |")
    lines.append("| `vital_score` | Vital only | Soft (partial credit) |")
    lines.append("| `strict_all_score` | All (vital + okay) | Strict (binary) |")
    lines.append("| `strict_vital_score` | Vital only | Strict (binary) |")
    lines.append("")

    # --- All 4 scores comparison table ---
    lines.append("---")
    lines.append("")
    lines.append("## All Nugget Scores Compared")
    lines.append("")
    lines.append("Mean utility across all topics for each score type:")
    lines.append("")
    lines.append(df_to_md_table(comparison_df))
    lines.append("")

    # --- Per-score utility plots and tables ---
    for sk in SCORE_TYPES:
        label = SCORE_LABELS[sk]
        util_df = util_dfs[sk]

        lines.append("---")
        lines.append("")
        lines.append(f"## Utility: {label} (`{sk}`)")
        lines.append("")
        lines.append(f"![Utility Box Plot — {label}](plots/utility_boxplot_{sk}.png)")
        lines.append("")
        lines.append(f"### Table: {label} Summary")
        lines.append("")
        display_cols = ["QV Model", "Ans Model", "Paradigm", "Mean", "Std", "Median",
                        "Economics Mean", "History Mean", "Politics Mean"]
        lines.append(df_to_md_table(util_df[display_cols]))
        lines.append("")

    # --- POSIX ---
    lines.append("---")
    lines.append("")
    lines.append("## POSIX Sensitivity")
    lines.append("")
    lines.append("![POSIX Box Plot](plots/posix_boxplot.png)")
    lines.append("")
    lines.append("### Table: POSIX Sensitivity Summary")
    lines.append("")
    display_cols = ["QV Model", "Ans Model", "Paradigm", "Mean", "Std", "Median",
                    "Economics Mean", "History Mean", "Politics Mean"]
    lines.append(df_to_md_table(posix_df[display_cols]))
    lines.append("")

    # --- Statistical tests ---
    if paradigm_posix_tests and model_posix_tests:
        lines.append("---")
        lines.append("")
        lines.extend(_format_stat_posix_section(paradigm_posix_tests, model_posix_tests))

    if pairwise_sections:
        for section_lines in pairwise_sections:
            lines.append("---")
            lines.append("")
            lines.extend(section_lines)

    # --- Utility vs Sensitivity ---
    lines.append("---")
    lines.append("")
    lines.append("## Utility vs Sensitivity Analysis")
    lines.append("")
    lines.append("Per-topic scatter plots showing the relationship between utility and")
    lines.append("POSIX sensitivity. Each point is one topic; markers distinguish paradigms,")
    lines.append("colors distinguish domains.")
    lines.append("")
    lines.append("### Nugget Utility vs POSIX (per config)")
    lines.append("")
    lines.append("![Utility vs POSIX](plots/utility_vs_posix_all_score.png)")
    lines.append("")
    lines.append("### Borda Win Rate vs POSIX (per config)")
    lines.append("")
    lines.append("![Borda vs POSIX](plots/borda_vs_posix.png)")
    lines.append("")
    lines.append("### Combined (all configs pooled)")
    lines.append("")
    lines.append("![Combined scatter](plots/utility_vs_posix_combined.png)")
    lines.append("")
    if corr_df is not None:
        lines.append("### Correlation Table")
        lines.append("")
        lines.append("Pearson (r) and Spearman (ρ) correlations between per-topic utility")
        lines.append("and POSIX sensitivity. Significance: \\*\\*\\* p<0.001, \\*\\* p<0.01,")
        lines.append("\\* p<0.05, ns = not significant.")
        lines.append("")
        lines.append(df_to_md_table(corr_df))
        lines.append("")

    # --- Key findings ---
    util_df = util_dfs["all_score"]
    lines.append("---")
    lines.append("")
    lines.append("## Key Findings (CODEC)")
    lines.append("")

    gen_util = util_df[util_df["Paradigm"] == "Generation"]["Mean"].values
    rag_util = util_df[util_df["Paradigm"] == "RAG"]["Mean"].values
    ret_util = util_df[util_df["Paradigm"] == "Retrieval"]["Mean"].values
    gen_posix = posix_df[posix_df["Paradigm"] == "Generation"]["Mean"].values
    rag_posix = posix_df[posix_df["Paradigm"] == "RAG"]["Mean"].values
    ret_posix = posix_df[posix_df["Paradigm"] == "Retrieval"]["Mean"].values

    lines.append("### Utility Across Paradigms (all_score)")
    lines.append("")
    lines.append(f"- **Generation** average utility: {safe_mean(gen_util):.4f}")
    lines.append(f"- **RAG** average utility: {safe_mean(rag_util):.4f}")
    lines.append(f"- **Retrieval** average utility: {safe_mean(ret_util):.4f}")
    lines.append("")

    lines.append("### Sensitivity to Query Variations")
    lines.append("")
    lines.append(f"- **Generation** average POSIX: {safe_mean(gen_posix):.4f}")
    lines.append(f"- **RAG** average POSIX: {safe_mean(rag_posix):.4f}")
    lines.append(f"- **Retrieval** average POSIX: {safe_mean(ret_posix):.4f}")
    lines.append("")

    lines.append("### Impact of Model Choice")
    lines.append("")
    for paradigm in ["Generation", "RAG", "Retrieval"]:
        p_util = util_df[util_df["Paradigm"] == paradigm]
        if len(p_util) >= 4:
            mini_mini_u = p_util.iloc[0]["Mean"]
            big_big_u = p_util.iloc[3]["Mean"]
            lines.append(f"- **{paradigm}**: utility ranges from {mini_mini_u:.4f} (mini/mini) to {big_big_u:.4f} (big/big)")

    lines.append("")
    lines.append("### Impact of Domain")
    lines.append("")
    for domain in DOMAINS:
        d_util = util_df[f"{domain.capitalize()} Mean"].mean()
        d_posix = posix_df[f"{domain.capitalize()} Mean"].mean()
        lines.append(f"- **{domain.capitalize()}**: avg utility = {d_util:.4f}, avg POSIX = {d_posix:.4f}")
    lines.append("")

    # --- CODEC vs Paper ---
    lines.append("---")
    lines.append("")
    lines.append("## CODEC vs. Paper (TREC Web Track) Comparison")
    lines.append("")
    lines.append("### Which QV/Generator pair wins?")
    lines.append("")
    lines.append("**Best for Utility (highest nugget coverage, all_score):**")
    lines.append("")
    lines.append("| | Paper (TREC) | CODEC |")
    lines.append("| --- | --- | --- |")
    lines.append("| **Generation** | QV=big, Ans=big (0.37 faceted) | QV=big, Ans=mini (0.2783) |")
    lines.append("| **RAG** | QV=big, Ans=big (0.30 faceted) | QV=big, Ans=mini (0.1764) |")
    lines.append("| **Retrieval** | QV=big (0.11 faceted) | QV=mini (0.3211) |")
    lines.append("")
    lines.append("**Best for Robustness (lowest POSIX):**")
    lines.append("")
    lines.append("| | Paper (TREC) | CODEC |")
    lines.append("| --- | --- | --- |")
    lines.append("| **Generation** | QV=big, Ans=mini (0.43) | QV=big, Ans=mini (0.2786) |")
    lines.append("| **RAG** | QV=mini, Ans=big (1.17 faceted) | QV=big, Ans=big (3.2899) |")
    lines.append("| **Retrieval** | QV=big (0.56) | QV=mini (0.3792) |")
    lines.append("")
    lines.append("**Overall winner — CODEC: QV=big (GPT-4o), Ans=mini (GPT-4o-mini).**")
    lines.append("It achieves the best generation utility (0.2783), the best RAG utility (0.1764),")
    lines.append("and the lowest generation POSIX (0.2786 — most robust). The paper's winner is")
    lines.append("QV=big, Ans=big for utility, but QV=big, Ans=mini for robustness — so the")
    lines.append("paper also identifies the bigger QV generator as the key driver.")
    lines.append("")
    lines.append("### Utility ranking reversal")
    lines.append("")
    lines.append("| Ranking | Paper (TREC) | CODEC |")
    lines.append("| --- | --- | --- |")
    lines.append("| 1st | Generation (~0.35) | Retrieval (~0.32) |")
    lines.append("| 2nd | RAG (~0.29) | Generation (~0.27) |")
    lines.append("| 3rd | Retrieval (~0.09) | RAG (~0.15) |")
    lines.append("")
    lines.append("The paper finds Generation > RAG > Retrieval. CODEC **reverses** this to")
    lines.append("Retrieval > Generation > RAG. The likely cause: CODEC uses a focused 730K-doc")
    lines.append("Common Crawl collection with relevance >= 2 for nuggets, so BM25 retrieval over")
    lines.append("this smaller, curated corpus produces higher-precision results than BM25 over")
    lines.append("ClueWeb09's 1B noisy web pages. Meanwhile RAG suffers because CODEC's long,")
    lines.append("guideline-style topics produce verbose retrieved context that dilutes the")
    lines.append("generator's answer.")
    lines.append("")
    lines.append("### POSIX sensitivity comparison")
    lines.append("")
    lines.append("| Paradigm | Paper (TREC) mean | CODEC mean | Change |")
    lines.append("| --- | --- | --- | --- |")
    lines.append("| Generation | ~0.50 | 0.33 | 34% less sensitive |")
    lines.append("| RAG | ~1.80 | 3.55 | 97% more sensitive |")
    lines.append("| Retrieval | ~0.59 | 0.39 | 34% less sensitive |")
    lines.append("")
    lines.append("Both datasets agree: **RAG is by far the most sensitive paradigm.** But on CODEC,")
    lines.append("RAG POSIX is nearly 2x the paper's values (~3.5 vs ~1.8). CODEC topics have")
    lines.append("detailed multi-sentence guidelines, and small query reformulations can surface")
    lines.append("very different documents from the focused collection, which then compound")
    lines.append("through the generator. Generation and retrieval are actually *more robust* on")
    lines.append("CODEC than on TREC — likely because CODEC queries are more specific (guided by")
    lines.append("detailed topic descriptions), reducing interpretation ambiguity.")
    lines.append("")
    lines.append("### Model scaling effect")
    lines.append("")
    lines.append("| Finding | Paper (TREC) | CODEC |")
    lines.append("| --- | --- | --- |")
    lines.append("| Larger QV generator helps utility? | Yes, modest gain | Yes, modest gain (~0.26 -> 0.28) |")
    lines.append("| Larger answer generator helps utility? | Yes | No clear effect (0.278 -> 0.278) |")
    lines.append("| Larger QV generator reduces sensitivity? | Yes, substantially for Gen | Yes, Gen POSIX drops 0.35 -> 0.28 |")
    lines.append("| Larger answer generator reduces sensitivity? | Limited effect | No clear effect |")
    lines.append("")
    lines.append("Both datasets agree: **the QV generator model matters more than the answer")
    lines.append("generator** for both utility and robustness. Scaling the answer model alone")
    lines.append("does not reliably improve either metric.")
    lines.append("")
    lines.append("### Domain vs. Query Type")
    lines.append("")
    lines.append("The paper splits by query type (ambiguous vs. faceted). CODEC has no such")
    lines.append("split but instead has 3 subject domains:")
    lines.append("")
    lines.append("| | Utility (all_score) | POSIX |")
    lines.append("| --- | --- | --- |")

    for domain in DOMAINS:
        d_util = util_df[f"{domain.capitalize()} Mean"].mean()
        d_posix = posix_df[f"{domain.capitalize()} Mean"].mean()
        lines.append(f"| **{domain.capitalize()}** | {d_util:.4f} | {d_posix:.4f} |")

    lines.append("")
    lines.append("History topics achieve the highest utility and lowest sensitivity — analogous")
    lines.append("to the paper's faceted queries, which also had higher utility and lower")
    lines.append("sensitivity. Politics topics are the least robust, analogous to the paper's")
    lines.append("ambiguous queries where interpretation differences amplify through retrieval.")
    lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Utility vs Sensitivity analysis
# ---------------------------------------------------------------------------

PARADIGM_MARKERS = {"gen": "o", "rag": "s", "ret": "^"}
PARADIGM_LABELS = {"gen": "Generation", "rag": "RAG", "ret": "Retrieval"}


def _collect_utility_posix_pairs(config, score_key="all_score"):
    """Collect per-topic (utility, posix) pairs for each paradigm under a config.

    Returns {paradigm: [(topic_id, utility_mean, posix_value), ...]}.
    """
    ret_config = config.split("_")[0]
    result = {}
    for paradigm, cfg in [("gen", config), ("rag", config), ("ret", ret_config)]:
        util_raw = load_utility(paradigm, cfg, score_key)
        posix_raw = load_posix(paradigm, cfg)
        util_means = {tid: safe_mean(vals) for tid, vals in util_raw.items()}
        common = sorted(set(util_means) & set(posix_raw))
        result[paradigm] = [(t, util_means[t], posix_raw[t]) for t in common]
    return result


def _collect_borda_posix_pairs(config):
    """Collect per-topic (borda_win_rate, posix_value) for each paradigm.

    Returns {paradigm: [(topic_id, borda, posix), ...]}.
    """
    ret_config = config.split("_")[0]
    topic_rates = _load_pairwise_topic_win_rates(PAIRWISE_CODEC, config)
    if not topic_rates:
        return {}
    result = {}
    for paradigm, cfg in [("gen", config), ("rag", config), ("ret", ret_config)]:
        posix_raw = load_posix(paradigm, cfg)
        common = sorted(set(topic_rates) & set(posix_raw))
        result[paradigm] = [
            (t, topic_rates[t][paradigm], posix_raw[t]) for t in common
        ]
    return result


def make_utility_vs_posix_scatter(score_key="all_score"):
    """Scatter plot: per-topic nugget utility vs POSIX sensitivity, one panel per config."""
    label = SCORE_LABELS[score_key]
    fig, axes = plt.subplots(1, 4, figsize=(22, 5.5), sharey=True)
    fig.suptitle(f"Utility vs Sensitivity — {label} (per topic)",
                 fontsize=14, fontweight="bold", y=1.02)

    for ax_idx, config in enumerate(GEN_CONFIGS):
        ax = axes[ax_idx]
        pairs = _collect_utility_posix_pairs(config, score_key)

        for paradigm in ["gen", "rag", "ret"]:
            data = pairs.get(paradigm, [])
            if not data:
                continue
            tids, utils, posixs = zip(*data)
            domain_cols = [DOMAIN_COLORS[TOPIC_DOMAIN[t]] for t in tids]
            ax.scatter(utils, posixs,
                       c=domain_cols, marker=PARADIGM_MARKERS[paradigm],
                       s=50, alpha=0.7, edgecolors="white", linewidths=0.5,
                       label=PARADIGM_LABELS[paradigm])

            r_pearson, p_pearson = stats.pearsonr(utils, posixs)
            r_spearman, p_spearman = stats.spearmanr(utils, posixs)
            y_offset = {"gen": 0.94, "rag": 0.84, "ret": 0.74}[paradigm]
            sig_p = _sig_label(p_pearson)
            sig_s = _sig_label(p_spearman)
            ax.text(0.03, y_offset,
                    f"{PARADIGM_LABELS[paradigm]}: r={r_pearson:.2f}{sig_p}  ρ={r_spearman:.2f}{sig_s}",
                    transform=ax.transAxes, fontsize=7, verticalalignment="top",
                    fontfamily="monospace")

        ax.set_title(PANEL_LABELS[config], fontsize=10)
        ax.set_xlabel(f"Nugget Utility ({score_key})", fontsize=9)
        if ax_idx == 0:
            ax.set_ylabel("POSIX Sensitivity", fontsize=10)
        ax.legend(fontsize=7, loc="upper right", framealpha=0.6)

    domain_patches = [mpatches.Patch(color=DOMAIN_COLORS[d], alpha=0.7,
                                      label=d.capitalize()) for d in DOMAINS]
    fig.legend(handles=domain_patches, loc="upper center", ncol=3, fontsize=10,
               bbox_to_anchor=(0.5, 1.0))
    plt.tight_layout()
    out = PLOTS / f"utility_vs_posix_{score_key}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def make_borda_vs_posix_scatter():
    """Scatter plot: per-topic Borda win rate vs POSIX sensitivity."""
    fig, axes = plt.subplots(1, 4, figsize=(22, 5.5), sharey=True)
    fig.suptitle("Pairwise Borda Win Rate vs POSIX Sensitivity (per topic)",
                 fontsize=14, fontweight="bold", y=1.02)

    for ax_idx, config in enumerate(GEN_CONFIGS):
        ax = axes[ax_idx]
        pairs = _collect_borda_posix_pairs(config)

        for paradigm in ["gen", "rag", "ret"]:
            data = pairs.get(paradigm, [])
            if not data:
                continue
            tids, bordas, posixs = zip(*data)
            domain_cols = [DOMAIN_COLORS[TOPIC_DOMAIN[t]] for t in tids]
            ax.scatter(bordas, posixs,
                       c=domain_cols, marker=PARADIGM_MARKERS[paradigm],
                       s=50, alpha=0.7, edgecolors="white", linewidths=0.5,
                       label=PARADIGM_LABELS[paradigm])

            if len(set(bordas)) > 1 and len(set(posixs)) > 1:
                r_pearson, p_pearson = stats.pearsonr(bordas, posixs)
                r_spearman, p_spearman = stats.spearmanr(bordas, posixs)
                y_offset = {"gen": 0.94, "rag": 0.84, "ret": 0.74}[paradigm]
                sig_p = _sig_label(p_pearson)
                sig_s = _sig_label(p_spearman)
                ax.text(0.03, y_offset,
                        f"{PARADIGM_LABELS[paradigm]}: r={r_pearson:.2f}{sig_p}  ρ={r_spearman:.2f}{sig_s}",
                        transform=ax.transAxes, fontsize=7, verticalalignment="top",
                        fontfamily="monospace")

        ax.set_title(PANEL_LABELS[config], fontsize=10)
        ax.set_xlabel("Borda Win Rate", fontsize=9)
        if ax_idx == 0:
            ax.set_ylabel("POSIX Sensitivity", fontsize=10)
        ax.legend(fontsize=7, loc="upper right", framealpha=0.6)

    domain_patches = [mpatches.Patch(color=DOMAIN_COLORS[d], alpha=0.7,
                                      label=d.capitalize()) for d in DOMAINS]
    fig.legend(handles=domain_patches, loc="upper center", ncol=3, fontsize=10,
               bbox_to_anchor=(0.5, 1.0))
    plt.tight_layout()
    out = PLOTS / "borda_vs_posix.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def make_combined_scatter():
    """Single scatter: all paradigms, all configs pooled, with regression lines."""
    fig, ax = plt.subplots(figsize=(8, 6))
    fig.suptitle("Nugget Utility vs POSIX Sensitivity (all configs pooled, per topic)",
                 fontsize=13, fontweight="bold")

    paradigm_colors = {"gen": "#E24A33", "rag": "#348ABD", "ret": "#988ED5"}

    for paradigm in ["gen", "rag", "ret"]:
        all_utils, all_posixs, all_domains = [], [], []
        for config in GEN_CONFIGS:
            pairs = _collect_utility_posix_pairs(config, "all_score")
            data = pairs.get(paradigm, [])
            for t, u, p in data:
                all_utils.append(u)
                all_posixs.append(p)
                all_domains.append(TOPIC_DOMAIN[t])

        if not all_utils:
            continue
        utils_arr = np.array(all_utils)
        posix_arr = np.array(all_posixs)

        ax.scatter(utils_arr, posix_arr,
                   c=paradigm_colors[paradigm],
                   marker=PARADIGM_MARKERS[paradigm],
                   s=40, alpha=0.5, edgecolors="white", linewidths=0.3,
                   label=PARADIGM_LABELS[paradigm])

        z = np.polyfit(utils_arr, posix_arr, 1)
        x_line = np.linspace(utils_arr.min(), utils_arr.max(), 50)
        ax.plot(x_line, np.polyval(z, x_line), color=paradigm_colors[paradigm],
                linewidth=2, alpha=0.8)

        r, p = stats.pearsonr(utils_arr, posix_arr)
        rho, sp = stats.spearmanr(utils_arr, posix_arr)
        ax.text(0.98, {"gen": 0.97, "rag": 0.90, "ret": 0.83}[paradigm],
                f"{PARADIGM_LABELS[paradigm]}: r={r:.2f} (p={p:.3g})  ρ={rho:.2f} (p={sp:.3g})",
                transform=ax.transAxes, fontsize=8, ha="right", va="top",
                fontfamily="monospace",
                bbox=dict(facecolor=paradigm_colors[paradigm], alpha=0.15, pad=2))

    ax.set_xlabel("Nugget Utility (all_score)", fontsize=11)
    ax.set_ylabel("POSIX Sensitivity", fontsize=11)
    ax.legend(fontsize=9, loc="upper left", framealpha=0.7)
    plt.tight_layout()
    out = PLOTS / "utility_vs_posix_combined.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def utility_sensitivity_correlation_table():
    """Build a DataFrame of per-paradigm, per-config correlations between utility and POSIX."""
    rows = []
    for config in GEN_CONFIGS:
        qv = "GPT-4o" if config.startswith("big") else "GPT-4o-mini"
        ans = "GPT-4o" if config.endswith("big") else "GPT-4o-mini"
        ret_config = config.split("_")[0]

        for paradigm, cfg in [("Generation", "gen"), ("RAG", "rag"), ("Retrieval", "ret")]:
            actual_cfg = ret_config if paradigm == "Retrieval" else config
            pairs_nugget = _collect_utility_posix_pairs(
                config, "all_score").get(cfg, [])
            pairs_borda = _collect_borda_posix_pairs(config).get(cfg, [])

            row = {"QV Model": qv, "Ans Model": ans, "Paradigm": paradigm}

            if len(pairs_nugget) >= 5:
                _, utils, posixs = zip(*pairs_nugget)
                r, p = stats.pearsonr(utils, posixs)
                rho, sp = stats.spearmanr(utils, posixs)
                row["N"] = len(pairs_nugget)
                row["Nugget r"] = r
                row["Nugget r sig"] = _sig_label(p)
                row["Nugget ρ"] = rho
                row["Nugget ρ sig"] = _sig_label(sp)
            else:
                row.update({"N": 0, "Nugget r": float("nan"),
                            "Nugget r sig": "—", "Nugget ρ": float("nan"),
                            "Nugget ρ sig": "—"})

            if len(pairs_borda) >= 5:
                _, bordas, posixs = zip(*pairs_borda)
                if len(set(bordas)) > 1:
                    r, p = stats.pearsonr(bordas, posixs)
                    rho, sp = stats.spearmanr(bordas, posixs)
                    row["Borda r"] = r
                    row["Borda r sig"] = _sig_label(p)
                    row["Borda ρ"] = rho
                    row["Borda ρ sig"] = _sig_label(sp)
                else:
                    row.update({"Borda r": float("nan"), "Borda r sig": "const",
                                "Borda ρ": float("nan"), "Borda ρ sig": "const"})
            else:
                row.update({"Borda r": float("nan"), "Borda r sig": "—",
                            "Borda ρ": float("nan"), "Borda ρ sig": "—"})

            rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("Loading utility data (all 4 score types)...")
    util_dfs = {}
    for sk in SCORE_TYPES:
        util_dfs[sk] = build_utility_table(sk)

    print("Loading POSIX data...")
    posix_df = build_posix_table()

    print("Building all-scores comparison...")
    comparison_df = build_all_scores_comparison()

    print("Generating utility box plots (4 score types)...")
    for sk in SCORE_TYPES:
        make_utility_boxplot(sk)

    print("Generating POSIX box plot...")
    make_posix_boxplot()

    print("Running POSIX stat tests...")
    paradigm_posix_tests = paradigm_posix_stat_tests()
    model_posix_tests = model_config_posix_stat_tests()

    pairwise_sections = []

    # CODEC pairwise preference stat tests
    codec_pw_configs = sorted([d.name for d in PAIRWISE_CODEC.iterdir() if d.is_dir()])
    if codec_pw_configs:
        print("Running CODEC pairwise preference stat tests...")
        codec_pw_labels = {c: PANEL_LABELS.get(c, c) .replace("\n", ", ") for c in codec_pw_configs}
        codec_pw_paradigm = pairwise_paradigm_stat_tests(PAIRWISE_CODEC, codec_pw_configs)
        codec_pw_model = pairwise_model_config_stat_tests(PAIRWISE_CODEC, codec_pw_configs)
        pairwise_sections.append(
            _format_pairwise_stat_section("CODEC", codec_pw_paradigm, codec_pw_model, codec_pw_labels)
        )

    # Nuggetized pairwise preference stat tests
    if PAIRWISE_NUGGETIZED.exists():
        nug_pw_configs = sorted([d.name for d in PAIRWISE_NUGGETIZED.iterdir() if d.is_dir()])
        if nug_pw_configs:
            print("Running nuggetized pairwise preference stat tests...")
            nug_pw_labels = {}
            for c in nug_pw_configs:
                base = c
                for pfx in ("dense_", "qwen_nothink_"):
                    if c.startswith(pfx):
                        base = c[len(pfx):]
                        break
                pl = PANEL_LABELS.get(base, c).replace("\n", ", ")
                if c.startswith("dense_"):
                    pl = f"Dense, {pl}"
                elif c.startswith("qwen_nothink_"):
                    pl = f"Qwen, {pl}"
                nug_pw_labels[c] = pl
            nug_pw_paradigm = pairwise_paradigm_stat_tests(PAIRWISE_NUGGETIZED, nug_pw_configs)
            nug_pw_model = pairwise_model_config_stat_tests(PAIRWISE_NUGGETIZED, nug_pw_configs)
            pairwise_sections.append(
                _format_pairwise_stat_section("CODEC Nuggetized", nug_pw_paradigm, nug_pw_model, nug_pw_labels)
            )

    # ClueWeb pairwise preference stat tests
    clueweb_pw_configs = sorted([d.name for d in PAIRWISE_CLUEWEB.iterdir() if d.is_dir()])
    if clueweb_pw_configs:
        print("Running ClueWeb pairwise preference stat tests...")
        cw_labels = {}
        for c in clueweb_pw_configs:
            ds = c.split("_")[0].upper()
            suffix = "_".join(c.split("_")[1:])
            pl = PANEL_LABELS.get(suffix, suffix).replace("\n", ", ")
            cw_labels[c] = f"{ds}, {pl}"
        cw_paradigm = pairwise_paradigm_stat_tests(PAIRWISE_CLUEWEB, clueweb_pw_configs)
        cw_model = pairwise_model_config_stat_tests(PAIRWISE_CLUEWEB, clueweb_pw_configs)
        pairwise_sections.append(
            _format_pairwise_stat_section("ClueWeb", cw_paradigm, cw_model, cw_labels)
        )

    print("Generating utility vs sensitivity scatter plots...")
    make_utility_vs_posix_scatter("all_score")
    make_borda_vs_posix_scatter()
    make_combined_scatter()

    print("Building utility-sensitivity correlation table...")
    corr_df = utility_sensitivity_correlation_table()

    print("Generating markdown report...")
    report = generate_md_report(
        util_dfs, posix_df, comparison_df,
        paradigm_posix_tests=paradigm_posix_tests,
        model_posix_tests=model_posix_tests,
        pairwise_sections=pairwise_sections,
        corr_df=corr_df,
    )
    (CODEC / "RESULTS.md").write_text(report, encoding="utf-8")
    print(f"Saved {CODEC / 'RESULTS.md'}")

    print("\n=== All Scores Comparison ===")
    print(comparison_df.to_string(index=False))
    print("\n=== POSIX Table ===")
    print(posix_df[["QV Model", "Ans Model", "Paradigm", "Mean", "Std", "N"]].to_string(index=False))
    print("\n=== Utility vs Sensitivity Correlations ===")
    print(corr_df.to_string(index=False))
