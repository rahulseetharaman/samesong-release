"""
Generate paper-style box plots for CODEC and ClueWeb benchmarks using
Ambiguous (A) / Faceted (F) topic classification — mirroring
Figures 1 & 2 from the SIGIR 2026 paper.

Utility is measured via pairwise Borda win rates (LLM-judged
head-to-head comparisons across paradigms).
Sensitivity is measured via POSIX.

Outputs:
  codec/plots/utility_af_boxplot.png        — CODEC utility
  codec/plots/posix_af_boxplot.png          — CODEC sensitivity
  codec/plots/utility_af_clueweb_boxplot.png — ClueWeb utility (cw09 + cw12)
"""

import json
import os
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

CODEC = Path(__file__).parent
PAIRWISE_CODEC = CODEC / "pairwise"
PAIRWISE_CLUEWEB = CODEC / "pairwise_clueweb"
POSIX_OUT = CODEC / "posix" / "out"
PLOTS = CODEC / "plots"
PLOTS.mkdir(exist_ok=True)

# ── CODEC topic classification ────────────────────────────────────────
# Faceted: explicit comparison, enumerated constraints, or specific
#          claim to evaluate.
# Ambiguous: broader phenomenon, trend, or debate where the boundaries
#            of relevance are less clear or open to interpretation.

CODEC_FACETED = {
    "economics-2",   "economics-4",   "economics-8",   "economics-12",
    "economics-13",  "economics-17",  "economics-19",  "economics-21",
    "history-1",     "history-12",    "history-13",    "history-15",
    "history-17",    "history-20",    "history-25",
    "politics-3",    "politics-7",    "politics-9",    "politics-12",
    "politics-16",   "politics-17",
}

CODEC_AMBIGUOUS = {
    "economics-1",   "economics-3",   "economics-6",   "economics-18",
    "economics-20",  "economics-23",
    "history-6",     "history-11",    "history-16",    "history-18",
    "history-19",    "history-23",    "history-24",
    "politics-1",    "politics-4",    "politics-5",    "politics-6",
    "politics-13",   "politics-20",   "politics-22",   "politics-23",
}

# ── ClueWeb topic classification (official TREC Web Track labels) ─────
# Source: TREC WT 2009 topics.full.xml and WT 2012 full-topics.xml

_CW09_AMBIGUOUS_NUMS = {6, 8, 13, 15, 19, 20, 23, 25, 28, 44, 49, 50}
_CW09_FACETED_NUMS = set(range(1, 51)) - _CW09_AMBIGUOUS_NUMS

_CW12_AMBIGUOUS_NUMS = {160, 162, 167, 170, 174, 176, 178, 180, 187, 192}
_CW12_FACETED_NUMS = set(range(151, 201)) - _CW12_AMBIGUOUS_NUMS

def _cw_topic_sets(ds):
    if ds == "cw09":
        return (
            {f"set_{n}" for n in _CW09_AMBIGUOUS_NUMS},
            {f"set_{n}" for n in _CW09_FACETED_NUMS},
        )
    elif ds == "cw12":
        return (
            {f"set_{n}" for n in _CW12_AMBIGUOUS_NUMS},
            {f"set_{n}" for n in _CW12_FACETED_NUMS},
        )
    return set(), set()

TOPIC_IDS = sorted([
    f.replace(".json", "")
    for f in os.listdir(CODEC / "queries" / "variants_mini")
    if f.endswith(".json")
])


def codec_topic_type(tid):
    if tid in CODEC_FACETED:
        return "F"
    if tid in CODEC_AMBIGUOUS:
        return "A"
    return None


def cw_topic_type(tid, ds):
    amb, fac = _cw_topic_sets(ds)
    if tid in fac:
        return "F"
    if tid in amb:
        return "A"
    return None


GEN_CONFIGS = ["mini_mini", "mini_big", "big_mini", "big_big"]

PANEL_LABELS = {
    "mini_mini": "QV Generator: GPT-4o-mini\nAnswer Generator: GPT-4o-mini",
    "mini_big":  "QV Generator: GPT-4o-mini\nAnswer Generator: GPT-4o",
    "big_mini":  "QV Generator: GPT-4o\nAnswer Generator: GPT-4o-mini",
    "big_big":   "QV Generator: GPT-4o\nAnswer Generator: GPT-4o",
}

# ── Loaders ───────────────────────────────────────────────────────────

def load_pairwise_borda(config, base_dir=None):
    """Load pairwise results and compute per-topic mean Borda win rates.

    For each topic, each paradigm's Borda score is computed from the
    head-to-head record: wins + 0.5*ties, normalized by total matchups.

    Returns {paradigm: {topic_id: borda_win_rate}}
    """
    if base_dir is None:
        base_dir = PAIRWISE_CODEC
    config_dir = base_dir / config
    if not config_dir.exists():
        return {}

    paradigms = ["gen", "rag", "ret"]
    pairs = [("gen", "rag"), ("gen", "ret"), ("rag", "ret")]
    result = {"gen": {}, "rag": {}, "ret": {}}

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

        for p in paradigms:
            result[p][tid] = borda[p] / max(1, total[p]) if total[p] > 0 else 0.5

    return result


MATCHUP_PAIRS = [("gen", "rag"), ("gen", "ret"), ("rag", "ret")]
MATCHUP_LABELS = {
    "gen_vs_rag": "Gen vs RAG",
    "gen_vs_ret": "Gen vs Ret",
    "rag_vs_ret": "RAG vs Ret",
}


def load_pairwise_margins(config, base_dir=None):
    """Load pairwise results and compute per-topic margin of victory.

    margin = (wins_a - wins_b) / (wins_a + wins_b + ties)
    Range: -1 (paradigm_b always wins) to +1 (paradigm_a always wins).

    Returns {matchup_key: {topic_id: margin}}
    """
    if base_dir is None:
        base_dir = PAIRWISE_CODEC
    config_dir = base_dir / config
    if not config_dir.exists():
        return {}

    result = {f"{a}_vs_{b}": {} for a, b in MATCHUP_PAIRS}

    for f in sorted(config_dir.glob("*.json")):
        if f.name == "summary.json":
            continue
        d = json.loads(f.read_text())
        tid = d.get("topic_id", f.stem)
        h2h = d.get("head_to_head", {})

        for pa, pb in MATCHUP_PAIRS:
            key = f"{pa}_vs_{pb}"
            if key not in h2h:
                continue
            rec = h2h[key]
            n = rec["wins_a"] + rec["wins_b"] + rec["ties"]
            result[key][tid] = (rec["wins_a"] - rec["wins_b"]) / max(1, n)

    return result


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


# ── Helpers ───────────────────────────────────────────────────────────

def type_borda_values(borda_by_topic, qtype, type_fn=None):
    """Extract per-topic Borda win rates for topics matching the given type."""
    if type_fn is None:
        type_fn = codec_topic_type
    return [v for tid, v in borda_by_topic.items()
            if type_fn(tid) == qtype]


def type_posix(posix_by_topic, qtype, type_fn=None):
    if type_fn is None:
        type_fn = codec_topic_type
    import math
    return [v for tid, v in posix_by_topic.items()
            if type_fn(tid) == qtype and not math.isnan(v)]


def safe_mean(vals):
    if isinstance(vals, np.ndarray):
        return float(np.nanmean(vals)) if len(vals) > 0 else float("nan")
    return statistics.mean(vals) if vals else float("nan")


# ── Plot style (matching Figures 1 & 2 from the paper) ────────────────

LIGHT_COLOR = "#D4B59E"   # Ambiguous — lighter (warm tan)
DARK_COLOR  = "#8B5E3C"   # Faceted   — darker  (warm brown)

BOX_WIDTH = 0.55
GAP_WITHIN = 1.0          # A-to-F spacing
GAP_BETWEEN = 1.8         # spacing between paradigm groups

WHIS = [2.5, 97.5]        # 95% data range for whiskers (matches paper)


def _boxplot_panel(ax, box_data, positions, box_colors, mean_vals,
                   ylabel, title, col_idx,
                   group_labels=("Generation", "RAG", "Retrieval")):
    """Draw one panel of a box plot. title is the panel title string."""
    bp = ax.boxplot(
        box_data, positions=positions, widths=BOX_WIDTH, patch_artist=True,
        showmeans=True, whis=WHIS,
        meanprops=dict(linestyle='--', linewidth=1.2, color='red'),
        meanline=True,
        medianprops=dict(color='black', linewidth=1.5),
        whiskerprops=dict(linewidth=0.8),
        capprops=dict(linewidth=0.8),
        flierprops=dict(marker='o', markersize=3, alpha=0.4),
    )

    for patch, color in zip(bp['boxes'], box_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.9)
        patch.set_edgecolor('black')
        patch.set_linewidth(0.6)

    n_groups = len(group_labels)
    tick_positions = []
    tick_labels = []
    for i in range(n_groups):
        tick_positions.extend([positions[i * 2], positions[i * 2 + 1]])
        tick_labels.extend(["A", "F"])

    ax.set_xticks(tick_positions)
    ax.set_xticklabels(tick_labels, fontsize=11)

    for i, pname in enumerate(group_labels):
        mid = (positions[i * 2] + positions[i * 2 + 1]) / 2
        ax.text(mid, -0.14, pname, ha='center', va='top', fontsize=12,
                transform=ax.get_xaxis_transform())

    for idx, (p, m) in enumerate(zip(positions, mean_vals)):
        q3 = np.percentile(box_data[idx], 75) if len(box_data[idx]) > 1 else m
        y_label = max(q3, m) + (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.02
        ax.text(p, y_label, f"{m:.2f}", ha='center', va='bottom', fontsize=10,
                color='black', fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.12', facecolor='white',
                          edgecolor='none', alpha=0.6))

    ax.set_title(title, fontsize=12, pad=10)
    if col_idx == 0:
        ax.set_ylabel(ylabel, fontsize=14)

    ax.grid(axis='y', alpha=0.25, linewidth=0.5)
    ax.set_xlim(positions[0] - 0.8, positions[-1] + 0.8)


def _make_borda_boxplot(base_dir, configs, type_fn, ylabel, filename,
                        panel_labels=None, nrows=1):
    """Generic box plot of per-topic Borda win rates."""
    if panel_labels is None:
        panel_labels = PANEL_LABELS
    ncols = len(configs) // nrows

    fig, axes = plt.subplots(nrows, ncols, figsize=(18, 5.5 * nrows),
                             sharey=True, squeeze=False)

    for ax_idx, config in enumerate(configs):
        row, col = divmod(ax_idx, ncols)
        ax = axes[row][col]
        borda = load_pairwise_borda(config, base_dir)
        if not borda:
            continue

        positions = []
        box_data = []
        box_colors = []
        mean_vals = []
        pos = 0

        for paradigm in ["gen", "rag", "ret"]:
            for qtype, color in [("A", LIGHT_COLOR), ("F", DARK_COLOR)]:
                vals = type_borda_values(borda[paradigm], qtype, type_fn)
                vals = vals if vals else [0]
                box_data.append(vals)
                positions.append(pos)
                box_colors.append(color)
                mean_vals.append(safe_mean(vals))
                pos += GAP_WITHIN
            pos += GAP_BETWEEN - GAP_WITHIN

        ax.set_ylim(-0.02, 1.08)
        label = panel_labels.get(config, config)
        _boxplot_panel(ax, box_data, positions, box_colors, mean_vals,
                       ylabel, label, col)

    legend_patches = [
        mpatches.Patch(color=LIGHT_COLOR, alpha=0.9, label="A: Ambiguous"),
        mpatches.Patch(color=DARK_COLOR, alpha=0.9, label="F: Faceted"),
    ]
    fig.legend(handles=legend_patches, loc='upper center', ncol=2, fontsize=12,
               bbox_to_anchor=(0.5, 1.0), frameon=False)

    plt.tight_layout(rect=[0, 0.02, 1, 0.94])
    out = PLOTS / filename
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def make_utility_boxplot():
    """CODEC: Box plot of per-topic Borda win rates (Figure 1 analog)."""
    _make_borda_boxplot(
        base_dir=PAIRWISE_CODEC,
        configs=GEN_CONFIGS,
        type_fn=codec_topic_type,
        ylabel="Pairwise Borda Win Rate",
        filename="utility_af_boxplot.png",
    )


def make_clueweb_utility_boxplot():
    """ClueWeb: Box plot of per-topic Borda win rates.

    Two rows: CW09 (TREC WT 2009) on top, CW12 (TREC WT 2012) on bottom.
    """
    cw_configs = []
    cw_labels = {}
    for ds in ["cw09", "cw12"]:
        for cfg in GEN_CONFIGS:
            full = f"{ds}_{cfg}"
            cw_configs.append(full)
            ds_label = "CW09" if ds == "cw09" else "CW12"
            cw_labels[full] = f"{ds_label}\n{PANEL_LABELS[cfg]}"

    def cw_type_fn(tid):
        for ds in ["cw09", "cw12"]:
            t = cw_topic_type(tid, ds)
            if t is not None:
                return t
        return None

    _make_borda_boxplot(
        base_dir=PAIRWISE_CLUEWEB,
        configs=cw_configs,
        type_fn=cw_type_fn,
        ylabel="Pairwise Borda Win Rate",
        filename="utility_af_clueweb_boxplot.png",
        panel_labels=cw_labels,
        nrows=2,
    )


def _make_margin_boxplot(base_dir, configs, type_fn, filename,
                         panel_labels=None, nrows=1):
    """Box plot of per-topic pairwise margin of victory, split by A/F."""
    if panel_labels is None:
        panel_labels = PANEL_LABELS
    ncols = len(configs) // nrows
    matchup_keys = [f"{a}_vs_{b}" for a, b in MATCHUP_PAIRS]

    fig, axes = plt.subplots(nrows, ncols, figsize=(18, 5.5 * nrows),
                             sharey=True, squeeze=False)

    for ax_idx, config in enumerate(configs):
        row, col = divmod(ax_idx, ncols)
        ax = axes[row][col]
        margins = load_pairwise_margins(config, base_dir)
        if not margins:
            continue

        positions = []
        box_data = []
        box_colors = []
        mean_vals = []
        pos = 0

        for mkey in matchup_keys:
            for qtype, color in [("A", LIGHT_COLOR), ("F", DARK_COLOR)]:
                vals = [v for tid, v in margins[mkey].items()
                        if type_fn(tid) == qtype]
                vals = vals if vals else [0]
                box_data.append(vals)
                positions.append(pos)
                box_colors.append(color)
                mean_vals.append(safe_mean(vals))
                pos += GAP_WITHIN
            pos += GAP_BETWEEN - GAP_WITHIN

        ax.set_ylim(-1.08, 1.08)
        ax.axhline(0, color='grey', linewidth=0.5, linestyle=':')
        label = panel_labels.get(config, config)
        matchup_names = [MATCHUP_LABELS[k] for k in matchup_keys]
        _boxplot_panel(ax, box_data, positions, box_colors, mean_vals,
                       "Margin of Victory", label, col,
                       group_labels=matchup_names)

    legend_patches = [
        mpatches.Patch(color=LIGHT_COLOR, alpha=0.9, label="A: Ambiguous"),
        mpatches.Patch(color=DARK_COLOR, alpha=0.9, label="F: Faceted"),
    ]
    fig.legend(handles=legend_patches, loc='upper center', ncol=2, fontsize=12,
               bbox_to_anchor=(0.5, 1.0), frameon=False)

    plt.tight_layout(rect=[0, 0.02, 1, 0.94])
    out = PLOTS / filename
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def make_margin_boxplot():
    """CODEC: Margin of victory boxplot split by A/F."""
    _make_margin_boxplot(
        base_dir=PAIRWISE_CODEC,
        configs=GEN_CONFIGS,
        type_fn=codec_topic_type,
        filename="margin_af_boxplot.png",
    )


def make_clueweb_margin_boxplot():
    """ClueWeb: Margin of victory boxplot split by A/F."""
    cw_configs = []
    cw_labels = {}
    for ds in ["cw09", "cw12"]:
        for cfg in GEN_CONFIGS:
            full = f"{ds}_{cfg}"
            cw_configs.append(full)
            ds_label = "CW09" if ds == "cw09" else "CW12"
            cw_labels[full] = f"{ds_label}\n{PANEL_LABELS[cfg]}"

    def cw_type_fn(tid):
        for ds in ["cw09", "cw12"]:
            t = cw_topic_type(tid, ds)
            if t is not None:
                return t
        return None

    _make_margin_boxplot(
        base_dir=PAIRWISE_CLUEWEB,
        configs=cw_configs,
        type_fn=cw_type_fn,
        filename="margin_af_clueweb_boxplot.png",
        panel_labels=cw_labels,
        nrows=2,
    )


QWEN_GEN_CONFIGS = ["qwen_mini_mini", "qwen_mini_big", "qwen_big_mini", "qwen_big_big"]

QWEN_PANEL_LABELS = {
    "qwen_mini_mini": "QV Generator: Qwen-8B\nAnswer Generator: Qwen-8B",
    "qwen_mini_big":  "QV Generator: Qwen-8B\nAnswer Generator: Qwen-32B",
    "qwen_big_mini":  "QV Generator: Qwen-32B\nAnswer Generator: Qwen-8B",
    "qwen_big_big":   "QV Generator: Qwen-32B\nAnswer Generator: Qwen-32B",
}

DENSE_GEN_CONFIGS = ["dense_mini_mini", "dense_mini_big", "dense_big_mini", "dense_big_big"]

DENSE_PANEL_LABELS = {
    "dense_mini_mini": "QV Generator: GPT-4o-mini\nAnswer Generator: GPT-4o-mini",
    "dense_mini_big":  "QV Generator: GPT-4o-mini\nAnswer Generator: GPT-4o",
    "dense_big_mini":  "QV Generator: GPT-4o\nAnswer Generator: GPT-4o-mini",
    "dense_big_big":   "QV Generator: GPT-4o\nAnswer Generator: GPT-4o",
}


def _make_posix_boxplot(configs, panel_labels, ret_map, type_fn, filename,
                        gen_map=None, rag_map=None, ymax=12):
    """Generic POSIX sensitivity boxplot with symlog y-axis.

    ret_map: dict mapping config name to retrieval POSIX config name.
    gen_map: optional dict mapping config name to gen POSIX config name.
    rag_map: optional dict mapping config name to rag POSIX config name.
    ymax: upper y-axis limit.
    """
    fig, axes = plt.subplots(1, 4, figsize=(18, 5.5), sharey=True)

    for ax_idx, config in enumerate(configs):
        ax = axes[ax_idx]
        gen_cfg = gen_map[config] if gen_map else config
        rag_cfg = rag_map[config] if rag_map else config
        ret_cfg = ret_map[config]

        paradigm_keys = ["gen", "rag", "ret"]
        paradigm_cfgs = [gen_cfg, rag_cfg, ret_cfg]

        positions = []
        box_data = []
        box_colors = []
        mean_vals = []
        pos = 0

        for pkey, pcfg in zip(paradigm_keys, paradigm_cfgs):
            data = load_posix(pkey, pcfg)
            for qtype, color in [("A", LIGHT_COLOR), ("F", DARK_COLOR)]:
                vals = type_posix(data, qtype, type_fn)
                vals = vals if vals else [0]
                box_data.append(vals)
                positions.append(pos)
                box_colors.append(color)
                mean_vals.append(safe_mean(vals))
                pos += GAP_WITHIN
            pos += GAP_BETWEEN - GAP_WITHIN

        ax.set_yscale('symlog', linthresh=1.0, linscale=0.6)
        ax.set_ylim(-0.05, ymax)
        if ymax <= 12:
            ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1, 2, 3, 4, 6, 8, 10])
            ax.set_yticklabels(['0', '0.2', '0.4', '0.6', '0.8',
                                '1', '2', '3', '4', '6', '8', '10'], fontsize=11)
        else:
            ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1, 2, 4, 6, 10, 15, 20, 30, 40])
            ax.set_yticklabels(['0', '0.2', '0.4', '0.6', '0.8',
                                '1', '2', '4', '6', '10', '15', '20', '30', '40'],
                               fontsize=11)

        bp = ax.boxplot(
            box_data, positions=positions, widths=BOX_WIDTH, patch_artist=True,
            showmeans=True, whis=WHIS,
            meanprops=dict(linestyle='--', linewidth=1.2, color='red'),
            meanline=True,
            medianprops=dict(color='black', linewidth=1.5),
            whiskerprops=dict(linewidth=0.8),
            capprops=dict(linewidth=0.8),
            flierprops=dict(marker='o', markersize=3, alpha=0.4),
        )

        for patch, color in zip(bp['boxes'], box_colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.9)
            patch.set_edgecolor('black')
            patch.set_linewidth(0.6)

        paradigm_names = ["Generation", "RAG", "Retrieval"]
        tick_positions = []
        tick_labels = []
        for i in range(3):
            tick_positions.extend([positions[i * 2], positions[i * 2 + 1]])
            tick_labels.extend(["A", "F"])

        ax.set_xticks(tick_positions)
        ax.set_xticklabels(tick_labels, fontsize=11)

        for i, pname in enumerate(paradigm_names):
            mid = (positions[i * 2] + positions[i * 2 + 1]) / 2
            ax.text(mid, -0.14, pname, ha='center', va='top', fontsize=12,
                    transform=ax.get_xaxis_transform())

        for idx, (p, m) in enumerate(zip(positions, mean_vals)):
            q3 = np.percentile(box_data[idx], 75) if len(box_data[idx]) > 1 else m
            offset = max(q3, m) * 0.12 + 0.05
            y_label = min(max(q3, m) + offset, ymax * 0.92)
            ax.text(p, y_label, f"{m:.2f}", ha='center', va='bottom', fontsize=10,
                    color='black', fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.12', facecolor='white',
                              edgecolor='none', alpha=0.7))

        ax.set_title(panel_labels[config], fontsize=12, pad=10)
        if ax_idx == 0:
            ax.set_ylabel("POSIX Sensitivity", fontsize=14)

        ax.grid(axis='y', alpha=0.25, linewidth=0.5)
        ax.set_xlim(positions[0] - 0.8, positions[-1] + 0.8)

    legend_patches = [
        mpatches.Patch(color=LIGHT_COLOR, alpha=0.9, label="A: Ambiguous"),
        mpatches.Patch(color=DARK_COLOR, alpha=0.9, label="F: Faceted"),
    ]
    fig.legend(handles=legend_patches, loc='upper center', ncol=2, fontsize=12,
               bbox_to_anchor=(0.5, 1.0), frameon=False)

    plt.tight_layout(rect=[0, 0.02, 1, 0.94])
    out = PLOTS / filename
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


# ── Main ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    all_topics = CODEC_FACETED | CODEC_AMBIGUOUS
    missing = set(TOPIC_IDS) - all_topics
    if missing:
        print(f"WARNING: unclassified topics: {sorted(missing)}")

    print(f"Faceted: {len(CODEC_FACETED)}, Ambiguous: {len(CODEC_AMBIGUOUS)}")

    make_margin_boxplot()
    make_clueweb_margin_boxplot()

    gpt_ret_map = {c: c.split("_")[0] for c in GEN_CONFIGS}
    qwen_ret_map = {c: "qwen_" + c.split("_")[1] for c in QWEN_GEN_CONFIGS}

    _make_posix_boxplot(GEN_CONFIGS, PANEL_LABELS, gpt_ret_map,
                        codec_topic_type, "posix_af_gpt_boxplot.png")
    _make_posix_boxplot(QWEN_GEN_CONFIGS, QWEN_PANEL_LABELS, qwen_ret_map,
                        codec_topic_type, "posix_af_qwen_boxplot.png")

    # Dense retrieval: Gen reuses sparse; Ret and RAG use dense
    dense_gen_map = {d: d.replace("dense_", "") for d in DENSE_GEN_CONFIGS}
    dense_ret_map = {d: "dense_" + d.split("_")[1] for d in DENSE_GEN_CONFIGS}
    _make_posix_boxplot(DENSE_GEN_CONFIGS, DENSE_PANEL_LABELS, dense_ret_map,
                        codec_topic_type, "posix_af_dense_boxplot.png",
                        gen_map=dense_gen_map)

    # Dense utility
    _make_borda_boxplot(
        base_dir=PAIRWISE_CODEC,
        configs=DENSE_GEN_CONFIGS,
        type_fn=codec_topic_type,
        ylabel="Pairwise Borda Win Rate",
        filename="utility_af_dense_boxplot.png",
        panel_labels=DENSE_PANEL_LABELS,
    )

    print("Done.")
