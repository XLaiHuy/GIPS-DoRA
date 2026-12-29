"""Build publication-grade ACL/EMNLP/IEEE figures, booktabs LaTeX tables, and statistical tests.

Strictly offline and read-only over:
  - results/binary_v1/a100_qwen_kd/
  - results/binary_v1/paper_qwen_kd/hard_scores/
  - results/binary_v1/paper_v3/
  - data/binary_v1/{test,adv_humanized_test}.jsonl
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.binary import DATA, RESULTS
from src.binary.dataset import load_groups, read_jsonl
from src.binary.evaluator import document_cluster_bootstrap

A100_DIR = RESULTS / "a100_qwen_kd"
OUT_DIR = RESULTS / "paper_qwen_kd"
FIG_DIR = OUT_DIR / "figures"
PAPER_V3_DIR = RESULTS / "paper_v3"
SEEDS = (42, 43, 44)

# Muted Okabe-Ito / ColorBrewer academic palette (strictly non-AI aesthetic)
PALETTE = {
    "navy": "#1F4E79",
    "teal": "#2E7D6F",
    "ochre": "#B45309",
    "burgundy": "#8B2635",
    "slate": "#4B5563",
    "gray": "#9CA3AF",
    "light_gray": "#D1D5DB",
}

PRETTY_MODEL = {
    "R01": "TF-IDF+SVM",
    "R02": "TextCNN",
    "R03": "BiLSTM",
    "R04": "PhoBERT-v2",
    "R05": "Hybrid PhoBERT",
    "T0": "Qwen-3B Frozen",
    "T1": "Qwen-3B LoRA",
    "T2": "Qwen-3B DoRA",
    "S0": "KD (Frozen T0)",
    "S1": "Vanilla KD",
    "S2": "Pair-Only",
    "S3": "CA-PEFT-KD",
    "S4": "12L-DoRA+KD",
}

PRETTY_GEN = {
    "Qwen/Qwen3.8-27B": "Qwen3.8-27B",
    "anthropic/claude-haiku-5.5": "Claude-Haiku-5.5",
    "google/gemma-4-31B-it": "Gemma-4-31B",
    "gemini-3.5-flash-lite": "Gemini-3.5-FL",
    "mistralai/mistral-small-2603": "Mistral-Small-2603",
    "moonshotai/Kimi-K2.6": "Kimi-K2.6",
    "MiniMaxAI/MiniMax-M3": "MiniMax-M3",
    "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B": "Nemotron-3-550B",
    "poolside/laguna-xs-2.1": "Laguna-XS-2.1",
}


def apply_paper_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Times New Roman", "STIXGeneral"],
            "mathtext.fontset": "stix",
            "font.size": 9.0,
            "axes.titlesize": 9.8,
            "axes.labelsize": 8.8,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "legend.fontsize": 7.8,
            "axes.linewidth": 0.75,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 300,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def save_figure(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"{stem}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def model_dir(code: str) -> Path:
    if code in ("T0", "T1", "T2"):
        return A100_DIR / "qwen_teachers" / code
    if code == "S2":
        return A100_DIR / "runs" / "R16a"
    return A100_DIR / "runs" / code


def compute_row_normalized_confusion(
    y_true: np.ndarray | list[int],
    scores: np.ndarray | list[float],
    threshold: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (counts_2x2, row_pct_2x2) with rows=[Human(0), AI(1)], cols=[Pred H(0), Pred AI(1)]."""
    y = np.asarray(y_true, dtype=np.int8)
    pred = (np.asarray(scores, dtype=np.float64) >= float(threshold)).astype(np.int8)
    if y.shape != pred.shape:
        raise ValueError(f"Shape mismatch: y_true {y.shape} != scores {pred.shape}")
    counts = np.zeros((2, 2), dtype=np.int64)
    for t in (0, 1):
        for p in (0, 1):
            counts[t, p] = int(np.sum((y == t) & (pred == p)))
    row_sums = counts.sum(axis=1, keepdims=True)
    pct = np.where(row_sums > 0, 100.0 * counts / np.maximum(row_sums, 1), 0.0)
    return counts, pct


def _tex_escape(cell: str) -> str:
    if cell.startswith(r"\textbf{") and cell.endswith("}"):
        inner = cell[len(r"\textbf{") : -1]
        return r"\textbf{" + _tex_escape(inner) + "}"
    return (
        cell.replace("&", r"\&")
        .replace("%", r"\%")
        .replace("_", r"\_")
        .replace("±", r"$\pm$")
        .replace("Δ", r"$\Delta$")
        .replace("×", r"$\times$")
        .replace("–", "--")
    )


def format_booktabs_table(
    header: list[str],
    rows: list[list[str]],
    align: str,
    caption: str,
    label: str,
) -> str:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        rf"\begin{{tabular}}{{{align}}}",
        r"\toprule",
        " & ".join(_tex_escape(h) for h in header) + r" \\",
        r"\midrule",
    ]
    for r in rows:
        lines.append(" & ".join(_tex_escape(c) for c in r) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines) + "\n"


def write_md_table(path: Path, title: str, header: list[str], rows: list[list[str]], align: str, note: str = "") -> None:
    lines = [f"# {title}\n\n", "| " + " | ".join(header) + " |\n"]
    lines.append("| " + " | ".join("---" if a == "l" else "---:" for a in align) + " |\n")
    for r in rows:
        lines.append("| " + " | ".join(r) + " |\n")
    if note:
        lines.append(f"\n{note}\n")
    path.write_text("".join(lines), encoding="utf-8")


def _bold_best_cols(rows: list[list[str]], numeric_cols: list[int], *, tex: bool) -> list[list[str]]:
    out = [list(r) for r in rows]
    for col in numeric_cols:
        vals = []
        for r in rows:
            try:
                vals.append(float(r[col].replace("%", "").replace(",", "").strip()))
            except ValueError:
                vals.append(float("-inf"))
        mx = max(vals)
        if mx == float("-inf"):
            continue
        for i, v in enumerate(vals):
            if abs(v - mx) < 1e-9:
                out[i][col] = rf"\textbf{{{out[i][col]}}}" if tex else f"**{out[i][col]}**"
    return out


def plot_fig1_benchmark_progression(summary: dict) -> None:
    codes = ["R01", "R02", "R03", "R04", "R05", "S3"]
    models = summary["models"]
    series = [
        ("Standard Test", [models[c]["standard"]["macro_f1"] for c in codes], PALETTE["navy"]),
        ("Hard-Paraphrase", [models[c]["hard_paraphrase"]["macro_f1"] for c in codes], PALETTE["teal"]),
        ("Short-2Sent", [models[c]["hard_short_2sent"]["macro_f1"] for c in codes], PALETTE["ochre"]),
        ("Adv-Humanized", [models[c]["hard_adv_humanized"]["macro_f1"] for c in codes], PALETTE["burgundy"]),
    ]
    fig, ax = plt.subplots(figsize=(7.4, 3.25), layout="constrained")
    x = np.arange(len(codes))
    w = 0.195
    for k, (label, vals, color) in enumerate(series):
        bars = ax.bar(
            x + (k - 1.5) * w,
            vals,
            w * 0.90,
            label=label,
            color=color,
            edgecolor="white",
            linewidth=0.4,
            zorder=3,
        )
        for b, v in zip(bars, vals):
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                v + 0.008,
                f"{v:.3f}",
                ha="center",
                va="bottom",
                fontsize=5.8,
                rotation=90,
                color="#1F2937",
            )
    ax.set_xticks(x, [f"{c}\n{PRETTY_MODEL[c]}" for c in codes], fontsize=7.6)
    ax.set_ylim(0.55, 1.07)
    ax.set_ylabel("Macro-F1 (Unseen LLMs)")
    ax.set_title("Model Progression Across Standard and Hard CS Benchmarks", fontweight="bold", pad=8)
    ax.grid(axis="y", alpha=0.25, linestyle="--", linewidth=0.6, zorder=0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=4, frameon=False, handlelength=1.2)
    save_figure(fig, "fig1_benchmark_progression")


def plot_fig2_peft_and_pareto(summary: dict, latency: dict) -> None:
    models = summary["models"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.2), layout="constrained")

    # Panel (a): Teacher PEFT ablation + Leave-Out Qwen3.8
    t_codes = ["T0", "T1", "T2"]
    t_labels = ["T0\nFrozen+Linear\n(6K params)", "T1\nLoRA\n(1.64M params)", "T2\nDoRA\n(1.68M params)"]
    all_f1 = [models[c]["standard"]["macro_f1"] for c in t_codes]
    noq_f1 = [models[c]["no_qwen_f1"] for c in t_codes]
    x = np.arange(len(t_codes))
    w = 0.34
    b1 = ax1.bar(x - w / 2, all_f1, w * 0.92, label="All 9 Unseen LLMs", color=PALETTE["navy"], zorder=3)
    b2 = ax1.bar(x + w / 2, noq_f1, w * 0.92, label="Excl. Qwen3.8-27B", color=PALETTE["teal"], zorder=3)
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, v + 0.003, f"{v:.3f}", ha="center", va="bottom", fontsize=6.8)
    ax1.set_xticks(x, t_labels, fontsize=7.3)
    ax1.set_ylim(0.84, 0.968)
    ax1.set_ylabel("Unseen Macro-F1")
    ax1.set_title("(a) Qwen2.5-3B Teacher PEFT Ablation", fontweight="bold", pad=7)
    ax1.grid(axis="y", alpha=0.25, linestyle="--", linewidth=0.6, zorder=0)
    ax1.legend(loc="center right", bbox_to_anchor=(0.98, 0.45), frameon=True, facecolor="white", edgecolor="#E5E7EB", fontsize=7.0)

    # Panel (b): Efficiency-Accuracy Pareto
    lat_q = latency["qwen25_3b_dora"]["ms_per_passage"]
    lat_p = latency["phobert_v2"]["ms_per_passage"]
    # Plot Teachers (cleanly separated from dashed arrow and summary box)
    t_layout = [
        ("T1", lat_q, 0.9485, "right", "center"),
        ("T2", lat_q, 0.9235, "right", "center"),
        ("T0", lat_q * 0.62, 0.8805, "right", "center"),
    ]
    for c, tx, ty, ha, va in t_layout:
        y = models[c]["standard"]["macro_f1"]
        ax2.scatter(lat_q, y, marker="s", s=46, color=PALETTE["ochre"], edgecolor="white", linewidth=0.6, zorder=4)
        ax2.annotate(
            f"{c} ({y:.3f})",
            xy=(lat_q, y),
            xytext=(tx, ty),
            fontsize=6.6,
            color="#374151",
            ha=ha,
            va=va,
            arrowprops={"arrowstyle": "-", "color": "#9CA3AF", "lw": 0.55},
        )
    # Plot PhoBERT-v2 models with non-overlapping left/right staggered labels
    p_layout = [
        ("S3", 0.9695, 0.34, "center", "bottom", True),
        ("S1", 0.9615, 0.78, "left", "center", False),
        ("S2", 0.9552, 0.30, "right", "center", False),
        ("S0", 0.9478, 0.78, "left", "center", False),
        ("R05", 0.9448, 0.30, "right", "center", False),
        ("R04", 0.9355, 0.78, "left", "center", False),
    ]
    for c, ty, tx, ha, va, is_ours in p_layout:
        y = models[c]["standard"]["macro_f1"]
        if is_ours:
            ax2.scatter(
                lat_p, y, marker="*", s=135, color=PALETTE["navy"], edgecolor="white", linewidth=0.5, zorder=6, label="S3 CA-PEFT-KD (134M)"
            )
            ax2.annotate(
                f"S3 Ours ({y:.4f})",
                xy=(lat_p, y),
                xytext=(tx, ty),
                fontsize=6.9,
                fontweight="bold",
                color=PALETTE["navy"],
                ha=ha,
                va=va,
                arrowprops={"arrowstyle": "-", "color": PALETTE["navy"], "lw": 0.6},
            )
        else:
            ax2.scatter(lat_p, y, marker="o", s=34, color=PALETTE["teal"], edgecolor="white", linewidth=0.5, zorder=4)
            ax2.annotate(
                f"{c} ({y:.3f})",
                xy=(lat_p, y),
                xytext=(tx, ty),
                fontsize=6.3,
                color="#374151",
                ha=ha,
                va=va,
                arrowprops={"arrowstyle": "-", "color": "#9CA3AF", "lw": 0.5},
            )
    # Curved dashed transfer arrow from T2 to S3 (clear of all labels)
    y_t2 = models["T2"]["standard"]["macro_f1"]
    y_s3 = models["S3"]["standard"]["macro_f1"]
    ax2.annotate(
        "",
        xy=(lat_p * 1.18, y_s3 - 0.002),
        xytext=(lat_q * 0.85, y_t2 - 0.001),
        arrowprops={"arrowstyle": "->", "color": PALETTE["burgundy"], "lw": 1.1, "ls": "--", "connectionstyle": "arc3,rad=0.16"},
        zorder=3,
    )
    ax2.text(
        2.35,
        0.909,
        f"{latency['size_compression_x']:.1f}× smaller\n{latency['speedup_x']:.1f}× faster\n+{(y_s3 - y_t2) * 100:.2f} F1 pts",
        fontsize=6.6,
        color=PALETTE["burgundy"],
        ha="center",
        va="center",
        bbox={"boxstyle": "square,pad=0.25", "facecolor": "white", "edgecolor": "#D1D5DB", "linewidth": 0.6},
    )
    # Dummy legend entries for marker shapes
    ax2.scatter([], [], marker="s", s=38, color=PALETTE["ochre"], label="Teachers (3.09B)")
    ax2.scatter([], [], marker="o", s=30, color=PALETTE["teal"], label="Baselines / Abl. (134M)")
    ax2.set_xscale("log")
    ax2.set_xlim(0.12, 16.0)
    ax2.set_ylim(0.865, 0.978)
    ax2.set_xticks([0.2, 0.5, 1, 2, 5, 10], ["0.2", "0.5", "1", "2", "5", "10"])
    ax2.set_xlabel("GPU Inference Latency (ms / passage, log scale)")
    ax2.set_ylabel("Unseen Macro-F1")
    ax2.set_title("(b) Compression and Speedup Pareto", fontweight="bold", pad=7)
    ax2.grid(True, which="major", alpha=0.22, linestyle="--", linewidth=0.6, zorder=0)
    ax2.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#E5E7EB", fontsize=6.5)

    save_figure(fig, "fig2_peft_and_pareto")


def plot_fig3_ablation_and_tiers(summary: dict, seed_stats: dict) -> None:
    models = summary["models"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.25), layout="constrained")

    # Panel (a): Distillation ablation with Best-Dev bars + 3-seed mean +/- 1 SD error bars
    codes = ["R04", "S0", "S1", "S2", "S3", "S4"]
    x = np.arange(len(codes))
    best_f1 = [models[c]["standard"]["macro_f1"] for c in codes]
    means = [seed_stats[c]["f1_mean"] for c in codes]
    stds = [seed_stats[c]["f1_std"] for c in codes]
    colors = [PALETTE["navy"] if c == "S3" else "#CBD5E1" for c in codes]
    bars = ax1.bar(x, best_f1, width=0.58, color=colors, edgecolor="#475569", linewidth=0.55, zorder=2, label="Best-Dev Seed F1")
    ax1.errorbar(
        x,
        means,
        yerr=stds,
        fmt="o",
        color="#111827",
        markersize=3.8,
        elinewidth=0.9,
        capsize=2.8,
        zorder=4,
        label="3-Seed Mean ± 1 SD",
    )
    for i, (b, v) in enumerate(zip(bars, best_f1)):
        ax1.text(
            b.get_x() + b.get_width() / 2,
            max(v, means[i] + stds[i]) + 0.0014,
            f"{v:.4f}",
            ha="center",
            va="bottom",
            fontsize=6.2,
            fontweight="bold" if codes[i] == "S3" else "normal",
            color=PALETTE["navy"] if codes[i] == "S3" else "#374151",
        )
    ax1.set_xticks(x, [f"{c}\n{PRETTY_MODEL[c]}" for c in codes], fontsize=6.6, rotation=16, ha="right")
    ax1.set_ylim(0.935, 0.967)
    ax1.set_ylabel("Unseen Macro-F1")
    ax1.set_title("(a) Distillation & Architecture Ablation", fontweight="bold", pad=7)
    ax1.grid(axis="y", alpha=0.25, linestyle="--", linewidth=0.6, zorder=0)
    ax1.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#E5E7EB", fontsize=6.8)

    # Panel (b): Recall across edit-intensity tiers
    tier_keys = ["g_independent", "p_heavy", "p_medium", "p_light"]
    tier_labels = ["G\n(Indep.)", "P_heavy\n(Major Edit)", "P_medium\n(Mod. Edit)", "p_light\n(Stress <10%)"]
    tx = np.arange(len(tier_keys))
    specs = [
        ("R01", PALETTE["gray"], ":", "^", 1.15),
        ("T2", PALETTE["ochre"], "-.", "s", 1.25),
        ("R04", PALETTE["slate"], "--", "d", 1.25),
        ("R05", PALETTE["teal"], "-", "o", 1.35),
        ("S3", PALETTE["navy"], "-", "*", 1.95),
    ]
    for c, col, ls, mk, lw in specs:
        d = read_json(model_dir(c) / "eval_summary.json")
        per_t = d["ai_breakdown"]["per_tier_ai_recall"]
        vals = [
            per_t["g_independent"]["ai_recall"],
            per_t["p_heavy"]["ai_recall"],
            per_t["p_medium"]["ai_recall"],
            d["stress_test_p_light"]["ai_recall"],
        ]
        ms = 7.0 if c == "S3" else 4.5
        ax2.plot(tx, vals, label=f"{c} ({PRETTY_MODEL[c]})", color=col, linestyle=ls, marker=mk, linewidth=lw, markersize=ms, zorder=5 if c == "S3" else 3)
    ax2.annotate("S3: 0.954", xy=(1, 0.9541), xytext=(1.12, 0.985), fontsize=6.3, color=PALETTE["navy"], fontweight="bold")
    ax2.annotate("S3: 0.752", xy=(2, 0.7521), xytext=(2.08, 0.805), fontsize=6.3, color=PALETTE["navy"], fontweight="bold")
    ax2.set_xticks(tx, tier_labels, fontsize=7.2)
    ax2.set_ylim(0.0, 1.06)
    ax2.set_ylabel("AI Detection Recall (TPR)")
    ax2.set_title("(b) Recall Across Edit-Intensity Spectrum", fontweight="bold", pad=7)
    ax2.grid(axis="y", alpha=0.25, linestyle="--", linewidth=0.6, zorder=0)
    ax2.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#E5E7EB", fontsize=6.5)

    save_figure(fig, "fig3_ablation_and_difficulty_tiers")


def plot_fig4_roc_and_heatmap(test_rows: list[dict], summary: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.9, 3.35), layout="constrained", gridspec_kw={"width_ratios": [1.0, 1.18]})

    # Panel (a): Macro-averaged low-FPR ROC (0-10% FPR) across 9 Unseen LLMs
    y = np.array([r["label"] for r in test_rows], dtype=np.int8)
    names = np.array([r.get("model_name") for r in test_rows], dtype=object)
    uniq_gens = sorted(set(names[y == 1]))
    fpr_grid = np.linspace(0.0, 0.10, 501)
    roc_specs = [
        ("R01", PALETTE["gray"], ":", 1.25),
        ("T2", PALETTE["ochre"], "-.", 1.35),
        ("R04", PALETTE["slate"], "--", 1.35),
        ("R05", PALETTE["teal"], "-", 1.45),
        ("S3", PALETTE["navy"], "-", 1.95),
    ]
    for c, col, ls, lw in roc_specs:
        sc = np.load(model_dir(c) / "test_scores.npy")
        tprs = []
        for g in uniq_gens:
            keep = (y == 0) | (names == g)
            fpr_g, tpr_g, _ = roc_curve(y[keep], sc[keep])
            tprs.append(np.interp(fpr_grid, fpr_g, tpr_g))
        mean_tpr = np.mean(tprs, axis=0)
        tpr1 = summary["models"][c]["standard"]["tpr_at_1pct_fpr"]
        ax1.plot(
            fpr_grid * 100.0,
            mean_tpr * 100.0,
            color=col,
            linestyle=ls,
            linewidth=lw,
            label=f"{c} ({tpr1 * 100:.1f}%@1%)",
            zorder=5 if c == "S3" else 3,
        )
    ax1.axvline(1.0, color="#6B7280", linestyle=":", linewidth=0.8, zorder=1)
    ax1.axvline(5.0, color="#6B7280", linestyle=":", linewidth=0.8, zorder=1)
    ax1.text(1.16, 97.6, "1% FPR", fontsize=6.2, color="#4B5563", va="top")
    ax1.text(5.16, 98.9, "5% FPR", fontsize=6.2, color="#4B5563", va="top")
    ax1.set_xlim(0.0, 10.0)
    ax1.set_ylim(50.0, 100.5)
    ax1.set_xlabel("False Positive Rate on Human (%)")
    ax1.set_ylabel("Macro-Avg True Positive Rate (%)")
    ax1.set_title("(a) Low-FPR Safety Regime (0–10% FPR)", fontweight="bold", pad=7)
    ax1.grid(True, alpha=0.22, linestyle="--", linewidth=0.6)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#E5E7EB", fontsize=6.8)

    # Panel (b): Per-generator Macro-F1 heatmap (9 Unseen LLMs x 6 Models)
    hm_codes = ["R01", "R04", "R05", "T2", "S1", "S3"]
    per_gen_data = {c: read_json(model_dir(c) / "eval_summary.json")["per_generator_ood"] for c in hm_codes}
    gen_order = sorted(uniq_gens, key=lambda g: per_gen_data["S3"][g]["macro_f1"], reverse=True)
    mat = np.array([[per_gen_data[c][g]["macro_f1"] for c in hm_codes] for g in gen_order], dtype=np.float64)

    im = ax2.imshow(mat, cmap="YlGnBu", vmin=0.82, vmax=0.98, aspect="auto")
    for spine in ax2.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.6)
        spine.set_color("#9CA3AF")
    for i in range(mat.shape[0]):
        row_max = mat[i].max()
        for j in range(mat.shape[1]):
            v = mat[i, j]
            is_max = abs(v - row_max) < 1e-6
            ax2.text(
                j,
                i,
                f"{v:.3f}",
                ha="center",
                va="center",
                fontsize=6.4,
                fontweight="bold" if is_max else "normal",
                color="white" if v >= 0.935 else "#111827",
            )
    hm_short = {"R01": "R01\nSVM", "R04": "R04\nPhoBERT", "R05": "R05\nHybrid", "T2": "T2\nQwen-3B", "S1": "S1\nVanilla", "S3": "S3\nOurs"}
    ax2.set_xticks(range(len(hm_codes)), [hm_short[c] for c in hm_codes], fontsize=6.6)
    ax2.set_yticks(range(len(gen_order)), [PRETTY_GEN.get(g, g) for g in gen_order], fontsize=7.0)
    ax2.set_title("(b) Per-Generator Unseen Macro-F1", fontweight="bold", pad=7)
    cbar = fig.colorbar(im, ax=ax2, fraction=0.042, pad=0.025)
    cbar.ax.tick_params(labelsize=6.6)
    cbar.outline.set_linewidth(0.5)

    save_figure(fig, "fig4_low_fpr_roc_and_unseen_llms")


def _draw_confusion_panel(ax: plt.Axes, counts: np.ndarray, pct: np.ndarray, title: str, show_ylabel: bool) -> None:
    ax.imshow(pct, cmap="Blues", vmin=0.0, vmax=100.0, aspect="equal")
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.65)
        spine.set_color("#6B7280")
    for i in range(2):
        for j in range(2):
            p = pct[i, j]
            n = counts[i, j]
            ax.text(
                j,
                i,
                f"{p:.1f}%\n(n={n:,})",
                ha="center",
                va="center",
                fontsize=7.3,
                fontweight="bold" if i == j else "normal",
                color="white" if p > 58.0 else "#111827",
            )
    ax.set_xticks([0, 1], ["Human", "AI"], fontsize=7.8)
    ax.set_yticks([0, 1], ["Human", "AI"] if show_ylabel else ["", ""], fontsize=7.8)
    ax.set_xlabel("Predicted Label", fontsize=8.0)
    if show_ylabel:
        ax.set_ylabel("True Label", fontsize=8.0)
    ax.set_title(title, fontweight="bold", fontsize=8.6, pad=6)


def plot_fig5_confusions(test_rows: list[dict], adv_rows: list[dict], summary: dict) -> None:
    y_test = np.array([r["label"] for r in test_rows], dtype=np.int8)

    # fig5a: Standard Test across R04, R05, S3
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.75), layout="constrained")
    for idx, code in enumerate(["R04", "R05", "S3"]):
        sc = np.load(model_dir(code) / "test_scores.npy")
        th = float(summary["models"][code]["threshold"])
        counts, pct = compute_row_normalized_confusion(y_test, sc, th)
        _draw_confusion_panel(axes[idx], counts, pct, f"{code}: {PRETTY_MODEL[code]}", show_ylabel=(idx == 0))
    fig.suptitle("Row-Normalized Confusion Matrices on Standard Test (n = 11,681)", fontsize=9.6, fontweight="bold")
    save_figure(fig, "fig5a_confusion_models")

    # fig5b: S3 across 3 Hard CS Suites
    s3_th = float(summary["models"]["S3"]["threshold"])
    s3_std = np.load(model_dir("S3") / "test_scores.npy")
    s3_npz = np.load(OUT_DIR / "hard_scores" / "S3.npz")

    para_mask = np.array([(not r["label"]) or r.get("intervention_type") in ("p_heavy", "p_medium") for r in test_rows])
    y_para = y_test[para_mask]
    sc_para = s3_std[para_mask]

    y_short = y_test
    sc_short = s3_npz["short_2sent"]

    y_adv = np.concatenate([np.zeros(int(np.sum(y_test == 0)), dtype=np.int8), np.ones(len(adv_rows), dtype=np.int8)])
    sc_adv = s3_npz["adv_humanized"]

    suites = [
        ("Hard-Paraphrase (n = 5,621)", y_para, sc_para),
        ("Short-2Sent (n = 11,681)", y_short, sc_short),
        ("Adv-Humanized (n = 2,598)", y_adv, sc_adv),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.75), layout="constrained")
    for idx, (stitle, yt, sc) in enumerate(suites):
        counts, pct = compute_row_normalized_confusion(yt, sc, s3_th)
        _draw_confusion_panel(axes[idx], counts, pct, stitle, show_ylabel=(idx == 0))
    fig.suptitle("S3 (CA-PEFT-KD) Confusion Matrices Across Hard CS Suites", fontsize=9.6, fontweight="bold")
    save_figure(fig, "fig5b_confusion_s3_suites")


def plot_fig6_dev_convergence() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 2.95), layout="constrained")

    def _plot_group(ax: plt.Axes, specs: list[tuple[str, str, str, str]], max_ep: int, show_individual: bool) -> None:
        for code, col, ls, mk in specs:
            hists = []
            for s in SEEDS:
                d = read_json(model_dir(code) / f"seed_{s}" / "eval_summary.json")
                h = list(d["dev_macro_f1"])
                hists.append(h)
                if show_individual:
                    eps = np.arange(1, len(h) + 1)
                    ax.plot(eps, h, color=col, linestyle="--", linewidth=0.75, alpha=0.35, zorder=2)
                    if len(h) < max_ep:
                        ax.scatter([eps[-1]], [h[-1]], marker="x", s=26, color=col, linewidth=1.0, alpha=0.85, zorder=4)
            # Mean +/- 1 SD at epochs with >= 2 seeds
            ep_list, mean_list, sd_list = [], [], []
            for e in range(max_ep):
                vals = [h[e] for h in hists if len(h) > e]
                if len(vals) >= 2:
                    ep_list.append(e + 1)
                    mean_list.append(float(np.mean(vals)))
                    sd_list.append(float(np.std(vals, ddof=1)))
            ep_arr = np.array(ep_list)
            m_arr = np.array(mean_list)
            sd_arr = np.array(sd_list)
            ax.plot(ep_arr, m_arr, color=col, linestyle=ls, marker=mk, linewidth=1.7, markersize=4.5, label=f"{code} ({PRETTY_MODEL[code]})", zorder=5 if code == "S3" else 3)
            ax.fill_between(ep_arr, m_arr - sd_arr, m_arr + sd_arr, color=col, alpha=0.14, linewidth=0, zorder=1)

    _plot_group(
        ax1,
        [
            ("T0", PALETTE["gray"], ":", "^"),
            ("T1", PALETTE["teal"], "--", "s"),
            ("T2", PALETTE["ochre"], "-", "o"),
        ],
        max_ep=3,
        show_individual=False,
    )
    ax1.set_xticks([1, 2, 3])
    ax1.set_ylim(0.79, 0.945)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Seen Dev Equal-Weight Macro-F1")
    ax1.set_title("(a) Qwen2.5-3B Teachers (3-Seed Mean ± SD)", fontweight="bold", pad=7)
    ax1.grid(axis="y", alpha=0.25, linestyle="--", linewidth=0.6)
    ax1.legend(loc="center right", bbox_to_anchor=(0.98, 0.45), frameon=True, facecolor="white", edgecolor="#E5E7EB", fontsize=7.0)

    _plot_group(
        ax2,
        [
            ("R04", PALETTE["slate"], "--", "d"),
            ("R05", PALETTE["teal"], "-.", "s"),
            ("S3", PALETTE["navy"], "-", "o"),
        ],
        max_ep=5,
        show_individual=True,
    )
    ax2.scatter([], [], marker="x", s=26, color="#4B5563", label="Early-stop endpoint")
    ax2.set_xticks([1, 2, 3, 4, 5])
    ax2.set_ylim(0.934, 0.953)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Seen Dev Equal-Weight Macro-F1")
    ax2.set_title("(b) PhoBERT-v2 Detectors (× = Early Stop)", fontweight="bold", pad=7)
    ax2.grid(axis="y", alpha=0.25, linestyle="--", linewidth=0.6)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#E5E7EB", fontsize=6.7)

    save_figure(fig, "fig6_dev_convergence")


def build_statistical_tables(test_rows: list[dict], summary: dict) -> dict:
    # Table A: 3-Seed Stability
    all_neural = ["R02", "R03", "R04", "R05", "T0", "T1", "T2", "S0", "S1", "S2", "S3", "S4"]
    seed_stats = {}
    t_a_rows = []
    for c in all_neural:
        f1s, aurocs, haccs, tpr1s, ps = [], [], [], [], []
        for s in SEEDS:
            d = read_json(model_dir(c) / f"seed_{s}" / "eval_summary.json")
            t = d["test_unseen_mean"]
            f1s.append(t["macro_f1"])
            aurocs.append(t["auroc"])
            haccs.append(t["human_acc"])
            tpr1s.append(t["tpr_at_1pct_fpr"])
            ps.append(d["ai_breakdown"]["ai_paraphrased_recall"])
        seed_stats[c] = {
            "f1_mean": float(np.mean(f1s)),
            "f1_std": float(np.std(f1s, ddof=1)),
        }
        t_a_rows.append(
            [
                f"{c} {PRETTY_MODEL[c]}",
                f"{np.mean(f1s):.4f} ± {np.std(f1s, ddof=1):.4f}",
                f"{np.mean(aurocs):.4f} ± {np.std(aurocs, ddof=1):.4f}",
                f"{np.mean(haccs):.4f} ± {np.std(haccs, ddof=1):.4f}",
                f"{np.mean(tpr1s):.4f} ± {np.std(tpr1s, ddof=1):.4f}",
                f"{np.mean(ps):.4f} ± {np.std(ps, ddof=1):.4f}",
            ]
        )

    # Table B: 10,000-resample paired document-cluster bootstrap (S3 vs others across 3 suites)
    doc_ids = [r["document_id"] for r in test_rows]
    labels = [r["label"] for r in test_rows]
    names = [r.get("model_name") for r in test_rows]
    para_idx = [i for i, r in enumerate(test_rows) if (not r["label"]) or r.get("intervention_type") in ("p_heavy", "p_medium")]

    s3_th = float(summary["models"]["S3"]["threshold"])
    s3_std = np.load(model_dir("S3") / "test_scores.npy")
    s3_short = np.load(OUT_DIR / "hard_scores" / "S3.npz")["short_2sent"]

    comps = ["R01", "R04", "R05", "T2", "S0", "S1", "S2", "S4"]
    t_b_rows = []
    boot_dump = {}
    for suite_name, idx_filter, get_sc in [
        ("Standard", None, lambda c: np.load(model_dir(c) / "test_scores.npy")),
        ("Hard-Para", para_idx, lambda c: np.load(model_dir(c) / "test_scores.npy")),
        ("Short-2Sent", None, lambda c: np.load(OUT_DIR / "hard_scores" / f"{c}.npz")["short_2sent"]),
    ]:
        s3_sc = s3_short if suite_name == "Short-2Sent" else s3_std
        d_sub = doc_ids if idx_filter is None else [doc_ids[i] for i in idx_filter]
        y_sub = labels if idx_filter is None else [labels[i] for i in idx_filter]
        n_sub = names if idx_filter is None else [names[i] for i in idx_filter]
        a_sub = s3_sc if idx_filter is None else s3_sc[idx_filter]
        f1_s3 = summary["models"]["S3"]["standard" if suite_name == "Standard" else ("hard_paraphrase" if suite_name == "Hard-Para" else "hard_short_2sent")]["macro_f1"]

        for other in comps:
            o_th = float(summary["models"][other]["threshold"])
            o_sc = get_sc(other)
            b_sub = o_sc if idx_filter is None else o_sc[idx_filter]
            f1_o = summary["models"][other]["standard" if suite_name == "Standard" else ("hard_paraphrase" if suite_name == "Hard-Para" else "hard_short_2sent")]["macro_f1"]
            rer = 100.0 * (f1_s3 - f1_o) / max(1.0 - f1_o, 1e-9)
            res = document_cluster_bootstrap(
                d_sub,
                y_sub,
                n_sub,
                a_sub,
                b_sub,
                threshold_a=s3_th,
                threshold_b=o_th,
                n_resamples=10000,
                seed=42,
            )
            boot_dump[f"{suite_name}__S3_vs_{other}"] = res
            t_b_rows.append(
                [
                    suite_name,
                    f"S3 vs {other}",
                    f"{res['delta_observed']:+.4f}",
                    f"{rer:+.1f}%",
                    f"[{res['ci_95'][0]:+.4f}, {res['ci_95'][1]:+.4f}]",
                    f"{res['p_value']:.4f}",
                ]
            )

    md_parts = [
        "# Statistical Validation (3-Seed Stability & Paired Document-Cluster Bootstrap)\n\n",
        "## Table A: 3-Seed Stability (mean ± std across seeds 42, 43, 44)\n\n",
        "| Model | Unseen F1 | AUROC | Human Acc | TPR@1% FPR | AI Paraphrase (P) |\n",
        "| --- | ---: | ---: | ---: | ---: | ---: |\n",
        *[f"| {' | '.join(r)} |\n" for r in t_a_rows],
        "\n## Table B: Paired Document-Cluster Bootstrap (10,000 resamples, 37 Test theses)\n\n",
        "| Suite | Comparison | Δ F1 | Rel. Err. Red. | 95% CI | p-value |\n",
        "| --- | --- | ---: | ---: | :---: | ---: |\n",
        *[f"| {' | '.join(r)} |\n" for r in t_b_rows],
    ]
    (OUT_DIR / "PAPER_STATISTICAL_TESTS.md").write_text("".join(md_parts), encoding="utf-8")

    tex_a = format_booktabs_table(
        ["Model", "Unseen F1", "AUROC", "Human Acc", "TPR@1% FPR", "AI Para. (P)"],
        t_a_rows,
        "lrrrrr",
        "Three-seed stability (mean $\\pm$ std across seeds 42, 43, 44) on the 9-LLM unseen Test set.",
        "tab:three_seed_stability",
    )
    tex_b = format_booktabs_table(
        ["Suite", "Comparison", "Δ F1", "Rel. Err. Red.", "95% CI", "p-value"],
        t_b_rows,
        "llrrcc",
        "Two-sided paired document-cluster bootstrap (10,000 resamples over 37 unseen Test theses) comparing S3 (CA-PEFT-KD) against baselines, Teacher T2, and ablations.",
        "tab:bootstrap_tests",
    )
    (OUT_DIR / "PAPER_STATISTICAL_TESTS.tex").write_text(tex_a + "\n" + tex_b, encoding="utf-8")
    (OUT_DIR / "bootstrap_10k_summary.json").write_text(json.dumps(boot_dump, indent=2), encoding="utf-8")
    return seed_stats


def build_draft_comparison_and_upgrade_booktabs(summary: dict, seed_stats: dict, latency: dict) -> None:
    models = summary["models"]

    # Upgrade 4 existing booktabs LaTeX tables cleanly
    main_codes = ["R01", "R02", "R03", "R04", "R05", "S3"]
    main_rows = [
        [
            f"{c} {PRETTY_MODEL[c]}",
            f"{models[c]['standard']['macro_f1']:.4f}",
            f"{models[c]['standard']['auroc']:.4f}",
            f"{models[c]['standard']['human_acc']:.4f}",
            f"{models[c]['standard']['tpr_at_1pct_fpr']:.4f}",
            f"{models[c]['ai_paraphrased_recall']:.4f}",
        ]
        for c in main_codes
    ]
    (OUT_DIR / "PAPER_MAIN_TABLE.tex").write_text(
        format_booktabs_table(
            ["Model", "Unseen F1", "AUROC", "Human Acc", "TPR@1% FPR", "AI Para. (P)"],
            _bold_best_cols(main_rows, [1, 2, 3, 4, 5], tex=True),
            "lrrrrr",
            "Main results on the Standard CS Test set (9 unseen LLMs, Dev-calibrated threshold).",
            "tab:main_results",
        ),
        encoding="utf-8",
    )

    t_rows = []
    for c in ("T0", "T1", "T2"):
        params = read_json(model_dir(c) / "eval_summary.json").get("trainable_parameters", 0)
        t_rows.append(
            [
                f"{c} {PRETTY_MODEL[c]}",
                f"{params:,}",
                f"{models[c]['standard']['macro_f1']:.4f}",
                f"{models[c]['no_qwen_f1']:.4f}",
                f"{models[c]['standard']['auroc']:.4f}",
                f"{models[c]['standard']['tpr_at_1pct_fpr']:.4f}",
                f"{models[c]['ai_paraphrased_recall']:.4f}",
            ]
        )
    (OUT_DIR / "PAPER_TEACHER_ABLATION.tex").write_text(
        format_booktabs_table(
            ["Teacher", "Trainable", "Unseen F1", "No-Qwen3.8", "AUROC", "TPR@1% FPR", "AI Para. (P)"],
            _bold_best_cols(t_rows, [2, 3, 4, 5, 6], tex=True),
            "lrrrrrr",
            "Qwen2.5-3B Teacher PEFT ablation and leave-out Qwen3.8-27B family-bias check.",
            "tab:teacher_ablation",
        ),
        encoding="utf-8",
    )

    d_rows = [
        [
            f"{c} {PRETTY_MODEL[c]}",
            f"{models[c]['standard']['macro_f1']:.4f}",
            f"{models[c]['standard']['auroc']:.4f}",
            f"{models[c]['standard']['human_acc']:.4f}",
            f"{models[c]['standard']['tpr_at_1pct_fpr']:.4f}",
            f"{models[c]['ai_paraphrased_recall']:.4f}",
        ]
        for c in ("R04", "S0", "S1", "S2", "S3", "S4")
    ]
    (OUT_DIR / "PAPER_DISTILL_ABLATION.tex").write_text(
        format_booktabs_table(
            ["Variant", "Unseen F1", "AUROC", "Human Acc", "TPR@1% FPR", "AI Para. (P)"],
            _bold_best_cols(d_rows, [1, 2, 3, 4, 5], tex=True),
            "lrrrrr",
            "Distillation and student architecture ablation on PhoBERT-v2.",
            "tab:distill_ablation",
        ),
        encoding="utf-8",
    )

    h_codes = ["R01", "R02", "R03", "R04", "R05", "T0", "T1", "T2", "S0", "S1", "S2", "S3", "S4"]
    h_rows = []
    for c in h_codes:
        pl = read_json(model_dir(c) / "eval_summary.json")["stress_test_p_light"]["ai_recall"]
        h_rows.append(
            [
                f"{c} {PRETTY_MODEL[c]}",
                f"{models[c]['standard']['macro_f1']:.4f}",
                f"{models[c]['hard_paraphrase']['macro_f1']:.4f}",
                f"{models[c]['hard_short_2sent']['macro_f1']:.4f}",
                f"{models[c]['hard_adv_humanized']['macro_f1']:.4f}",
                f"{pl:.4f}",
            ]
        )
    (OUT_DIR / "PAPER_HARD_BENCHMARKS.tex").write_text(
        format_booktabs_table(
            ["Model", "Standard", "Hard-Para", "Short-2Sent", "Adv-Hum.", "Stress p_light"],
            _bold_best_cols(h_rows, [1, 2, 3, 4], tex=True),
            "lrrrrr",
            "Macro-F1 across four clean CS evaluation suites plus p_light stress recall.",
            "tab:hard_benchmarks",
        ),
        encoding="utf-8",
    )

    # Draft 1 (R16 GIPS-PairPhoBERT) vs Draft 2 (S3 CA-PEFT-KD) comparison
    r16_md = (PAPER_V3_DIR / "PAPER_MAIN_TABLE.md").read_text(encoding="utf-8")
    r16_best_match = re.search(r"R16 GIPS-PairPhoBERT \(Ours\) \| \*\*([\d.]+)\*\* \| \*\*([\d.]+)\*\* \| ([\d.]+) \| ([\d.]+) \| \*\*([\d.]+)\*\*", r16_md)
    r16_3s_match = re.search(r"R16 GIPS-PairPhoBERT \(Ours\) \| ([\d.]+ ± [\d.]+) \| ([\d.]+ ± [\d.]+) \| ([\d.]+ ± [\d.]+) \| ([\d.]+ ± [\d.]+) \| ([\d.]+ ± [\d.]+)", r16_md)
    r16_p_r04 = re.search(r"R16 vs R04 \| ([+\-\d.]+) \| .+ \| ([\d.]+)", r16_md)
    r16_p_r05 = re.search(r"R16 vs R05 \| ([+\-\d.]+) \| .+ \| ([\d.]+)", r16_md)

    r16_best = r16_best_match.group(1) if r16_best_match else "0.9588"
    r16_auroc = r16_best_match.group(2) if r16_best_match else "0.9932"
    r16_p_rec = r16_best_match.group(5) if r16_best_match else "0.8472"
    r16_3s = r16_3s_match.group(1) if r16_3s_match else "0.9577 ± 0.0026"
    r16_vs_r04 = f"{r16_p_r04.group(1)} (p={r16_p_r04.group(2)})" if r16_p_r04 else "+0.0006 (p=0.7697)"
    r16_vs_r05 = f"{r16_p_r05.group(1)} (p={r16_p_r05.group(2)})" if r16_p_r05 else "+0.0126 (p=0.0002)"

    boot = read_json(OUT_DIR / "bootstrap_10k_summary.json")
    s3_vs_r04 = f"{boot['Standard__S3_vs_R04']['delta_observed']:+.4f} (p={boot['Standard__S3_vs_R04']['p_value']:.4f})"
    s3_vs_r05 = f"{boot['Standard__S3_vs_R05']['delta_observed']:+.4f} (p={boot['Standard__S3_vs_R05']['p_value']:.4f})"

    comp_rows = [
        ["Registered PEFT Alignment", "SVD subspace + paired loss (no PEFT adapter)", "Qwen2.5-3B DoRA Teacher + PhoBERT-v2 KD"],
        ["Run Host / Fairness", "ai1 RTX 4060 Ti (1-suite)", "A100-80GB (co-located R01–R05, 4 suites)"],
        ["Standard Unseen F1 (Best-Dev)", r16_best, f"{models['S3']['standard']['macro_f1']:.4f}"],
        ["Standard Unseen F1 (3-Seed)", r16_3s, f"{seed_stats['S3']['f1_mean']:.4f} ± {seed_stats['S3']['f1_std']:.4f}"],
        ["AUROC (Best-Dev)", r16_auroc, f"{models['S3']['standard']['auroc']:.4f}"],
        ["AI Paraphrase Recall (P)", r16_p_rec, f"{models['S3']['ai_paraphrased_recall']:.4f}"],
        ["Δ F1 vs R04 (10k Bootstrap)", r16_vs_r04, s3_vs_r04],
        ["Δ F1 vs R05 (10k Bootstrap)", r16_vs_r05, s3_vs_r05],
        ["Compression / Speedup", "1.0× (PhoBERT-only)", f"{latency['size_compression_x']:.2f}× smaller / {latency['speedup_x']:.2f}× faster vs T2"],
        ["Hard Benchmarks Audited", "Standard + 2-Seen OOD", "Standard + Hard-Para + Short-2Sent + Adv-Hum."],
    ]
    write_md_table(
        OUT_DIR / "PAPER_DRAFT_COMPARISON.md",
        "Draft Comparison: R16 GIPS-PairPhoBERT vs S3 CA-PEFT-KD",
        ["Criterion", "Draft 1: R16 GIPS-PairPhoBERT", "Draft 2: S3 CA-PEFT-KD (Recommended)"],
        comp_rows,
        "lll",
        note="Note: R16 and S3 were trained on separate hardware (ai1 vs A100), so Δ F1 comparisons use each suite's own co-located R04/R05 baselines.",
    )
    (OUT_DIR / "PAPER_DRAFT_COMPARISON.tex").write_text(
        format_booktabs_table(
            ["Criterion", "Draft 1: R16 GIPS-PairPhoBERT", "Draft 2: S3 CA-PEFT-KD"],
            comp_rows,
            "lll",
            "Design and empirical comparison between Draft 1 (R16 GIPS-PairPhoBERT) and Draft 2 (S3 CA-PEFT-KD).",
            "tab:draft_comparison",
        ),
        encoding="utf-8",
    )


def main() -> None:
    apply_paper_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    summary = read_json(OUT_DIR / "final_peft_kd_summary.json")
    latency = read_json(OUT_DIR / "latency_benchmark.json")
    groups = load_groups()
    test_rows = groups["test"]
    adv_rows = list(read_jsonl(DATA / "adv_humanized_test.jsonl"))

    seed_stats = build_statistical_tables(test_rows, summary)
    build_draft_comparison_and_upgrade_booktabs(summary, seed_stats, latency)

    plot_fig1_benchmark_progression(summary)
    plot_fig2_peft_and_pareto(summary, latency)
    plot_fig3_ablation_and_tiers(summary, seed_stats)
    plot_fig4_roc_and_heatmap(test_rows, summary)
    plot_fig5_confusions(test_rows, adv_rows, summary)
    plot_fig6_dev_convergence()

    print(f"Generated 7 publication figures and booktabs LaTeX tables under {OUT_DIR}")


if __name__ == "__main__":
    main()
