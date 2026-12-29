"""Build streamlined paper_v3 tables (Markdown + LaTeX) and 3 publication figures."""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.binary import DATA, RESULTS
from src.binary.dataset import read_jsonl
from src.binary.encoding import encode, load_backbone
from src.binary.evaluator import document_cluster_bootstrap
from src.binary.gips_extractor import compute_repr_gips_retention, output_cache_path
from src.binary.models import BinaryPEFTDetector

MAIN_RUNS = (
    ("R01", "TF-IDF + SVM"),
    ("R02", "TextCNN"),
    ("R03", "BiLSTM"),
    ("R04", "PhoBERT-v2"),
    ("R05", "Hybrid PhoBERT"),
    ("R16", "GIPS-PairPhoBERT (Ours)"),
)
ABLATION_RUNS = (
    ("R04", "PhoBERT-v2 (BCE)"),
    ("R16a", "+ Paired Margin (w_P=2)"),
    ("R16b", "+ GIPS Subspace Align"),
    ("R16", "GIPS-PairPhoBERT (Full)"),
)
PEFT_RUNS = (
    ("R06", "PhoBERT DoRA"),
    ("R08", "PhoBERT GIPS-Hard"),
    ("R10", "PhoBERT Random"),
    ("R12", "PhoBERT GIPS-Soft"),
    ("R14", "Hybrid + PhoBERT GIPS-Soft"),
    ("R07", "XLM-R DoRA"),
    ("R09", "XLM-R GIPS-Hard"),
    ("R11", "XLM-R Random"),
    ("R13", "XLM-R GIPS-Soft"),
    ("R15", "Hybrid + XLM-R GIPS-Soft"),
)
LOW_DIV_FOLDS = (
    ("fold1_deepseek_llama", "Fold 1 (DeepSeek + Llama)"),
    ("fold2_glm_gpt", "Fold 2 (GLM-4 + GPT)"),
    ("fold3_llama_phi", "Fold 3 (Llama + Phi)"),
)
COLORS = ("#475569", "#0F766E", "#B45309", "#1D4ED8")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_fig(fig, folder: Path, name: str):
    for ext in ("pdf", "png"):
        fig.savefig(folder / f"{name}.{ext}", dpi=250, bbox_inches="tight")
    plt.close(fig)


def seed_stat(run_dir: Path, metric_fn):
    paths = sorted(run_dir.glob("seed_*/eval_summary.json"))
    if not paths:
        s = run_dir / "eval_summary.json"
        if not s.is_file():
            return None
        paths = [s]
    vals = []
    for p in paths:
        v = metric_fn(read_json(p))
        if v is not None:
            vals.append(float(v))
    if not vals:
        return None
    return {
        "n": len(vals),
        "mean": float(np.mean(vals)),
        "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
    }


def fmt_stat(st):
    if st is None:
        return "--"
    return f"{st['mean']:.4f}" if st["n"] == 1 else f"{st['mean']:.4f} ± {st['std']:.4f}"


def ensure_r04_repr_retention(out_dir: Path, r04_summary: dict):
    cache_json = out_dir / "r04_repr_retention.json"
    if cache_json.is_file():
        return read_json(cache_json)["r_gips_repr_retained"]
    q_path = output_cache_path("phobert", tag="full")
    best_seed = r04_summary["seed"]
    ckpt_path = RESULTS / "runs" / "R04" / f"seed_{best_seed}" / "best.pt"
    if not (q_path.is_file() and ckpt_path.is_file()):
        return None
    print(f"Measuring R04 (seed={best_seed}) R_GIPS_repr on Test Unseen...", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    q_out = torch.load(q_path, map_location="cpu", weights_only=True)
    test_rows = list(read_jsonl(DATA / "test.jsonl"))
    encoder, tokenizer = load_backbone("phobert")
    tokens_test, _ = encode(test_rows, "phobert", tokenizer)
    model = BinaryPEFTDetector(encoder, "full_ft")
    state = torch.load(ckpt_path, weights_only=True, map_location="cpu")
    model.load_state_dict(state, strict=False)
    model.to(device)
    val = compute_repr_gips_retention(
        model, test_rows, tokens_test, tokenizer.pad_token_id, q_out, device, batch_size=32
    )
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    cache_json.write_text(
        json.dumps({"seed": best_seed, "r_gips_repr_retained": val}, indent=2),
        encoding="utf-8",
    )
    return val


def write_md_and_tex(out_dir: Path, stem: str, title: str, header: list[str], rows: list[list[str]], align: str):
    md_lines = [f"# {title}\n\n", "| " + " | ".join(header) + " |\n"]
    sep = ["---" if a == "l" else "---:" for a in align]
    md_lines.append("| " + " | ".join(sep) + " |\n")
    for r in rows:
        md_lines.append("| " + " | ".join(r) + " |\n")
    (out_dir / f"{stem}.md").write_text("".join(md_lines), encoding="utf-8")

    tex_lines = [f"\\begin{{tabular}}{{{align}}}", "\\hline"]
    for i, r in enumerate([header, *rows]):
        clean = [
            c.replace("%", r"\%")
            .replace("_", r"\_")
            .replace("±", r"$\pm$")
            .replace("Δ", r"$\Delta$")
            for c in r
        ]
        tex_lines.append(" & ".join(clean) + r" \\")
        if i == 0:
            tex_lines.append("\\hline")
    tex_lines.extend(["\\hline", "\\end{tabular}"])
    (out_dir / f"{stem}.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")


def main():
    out_dir = RESULTS / "paper_v3"
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    runs_dir = RESULTS / "runs"
    test_rows = list(read_jsonl(DATA / "test.jsonl"))
    doc_ids = [r["document_id"] for r in test_rows]
    labels = [r["label"] for r in test_rows]
    models_col = [r.get("model_name") for r in test_rows]

    def load_run(rid):
        p = runs_dir / rid / "eval_summary.json"
        return read_json(p) if p.is_file() else None

    def bootstrap_pair(a_id, b_id):
        da, db = load_run(a_id), load_run(b_id)
        pa, pb = runs_dir / a_id / "test_scores.npy", runs_dir / b_id / "test_scores.npy"
        if not (da and db and pa.is_file() and pb.is_file()):
            return None
        sa, sb = np.load(pa), np.load(pb)
        ta = float(da.get("decision_threshold", 0.0))
        tb = float(db.get("decision_threshold", 0.0))
        return document_cluster_bootstrap(
            doc_ids, labels, models_col, sa, sb, threshold_a=ta, threshold_b=tb
        )

    # 1. PAPER_MAIN_TABLE (6 rows x 5 core metrics)
    main_header = ["Model", "Unseen F1", "AUROC", "Human Acc", "TPR@1% FPR", "AI viết lại (P)"]
    main_raw = []
    main_data = {}
    for rid, label in MAIN_RUNS:
        d = load_run(rid)
        if d is None:
            continue
        main_data[rid] = d
        t = d["test_unseen_mean"]
        p_rec = (d.get("ai_breakdown") or {}).get("ai_paraphrased_recall", 0.0)
        main_raw.append(
            (rid, label, [t["macro_f1"], t["auroc"], t["human_acc"], t["tpr_at_1pct_fpr"], p_rec])
        )
    col_best = [max(r[2][j] for r in main_raw) for j in range(5)]
    main_rows = []
    for rid, label, vals in main_raw:
        formatted = [
            f"**{v:.4f}**" if abs(v - col_best[j]) < 1e-6 else f"{v:.4f}"
            for j, v in enumerate(vals)
        ]
        main_rows.append([f"{rid} {label}", *formatted])
    write_md_and_tex(
        out_dir,
        "PAPER_MAIN_TABLE",
        "Main Results (6 Models × 5 Metrics, Best-Dev Seed, Dev-Calibrated Threshold)",
        main_header,
        main_rows,
        "lrrrrr",
    )
    # Append 3-seed stability + cluster bootstrap to PAPER_MAIN_TABLE.md
    extra_md = ["\n## 3-Seed Stability (`mean ± std`, Dev-Calibrated)\n\n"]
    extra_md.append("| Model | Unseen F1 | AUROC | Human Acc | TPR@1% FPR | AI viết lại (P) |\n")
    extra_md.append("| --- | ---: | ---: | ---: | ---: | ---: |\n")
    for rid, label in MAIN_RUNS:
        rdir = runs_dir / rid
        if not rdir.is_dir():
            continue
        extra_md.append(
            "| "
            + " | ".join(
                [
                    f"{rid} {label}",
                    fmt_stat(seed_stat(rdir, lambda x: x["test_unseen_mean"]["macro_f1"])),
                    fmt_stat(seed_stat(rdir, lambda x: x["test_unseen_mean"]["auroc"])),
                    fmt_stat(seed_stat(rdir, lambda x: x["test_unseen_mean"]["human_acc"])),
                    fmt_stat(seed_stat(rdir, lambda x: x["test_unseen_mean"]["tpr_at_1pct_fpr"])),
                    fmt_stat(
                        seed_stat(
                            rdir,
                            lambda x: (x.get("ai_breakdown") or {}).get("ai_paraphrased_recall"),
                        )
                    ),
                ]
            )
            + " |\n"
        )
    extra_md.append("\n## Document-Cluster Paired Bootstrap (`10,000` resamples, 37 Test Docs)\n\n")
    extra_md.append("| Comparison | Δ Unseen F1 | 95% CI | Two-sided p-value |\n")
    extra_md.append("| --- | ---: | ---: | ---: |\n")
    for a_id, b_id in (("R16", "R04"), ("R16", "R05"), ("R16", "R01"), ("R16a", "R04"), ("R16b", "R04")):
        res = bootstrap_pair(a_id, b_id)
        if res is not None:
            extra_md.append(
                f"| {a_id} vs {b_id} | {res['delta_observed']:+.4f} | "
                f"[{res['ci_95'][0]:+.4f}, {res['ci_95'][1]:+.4f}] | {res['p_value']:.4f} |\n"
            )
    with (out_dir / "PAPER_MAIN_TABLE.md").open("a", encoding="utf-8") as fh:
        fh.writelines(extra_md)

    # 2. PAPER_ABLATION_TABLE (Part A: Ours components, Part B: PEFT R06-R15)
    r04_repr = ensure_r04_repr_retention(out_dir, main_data["R04"]) if "R04" in main_data else None
    abl_header = [
        "Variant",
        "Best-Dev F1",
        "3-Seed F1",
        "AUROC",
        "TPR@1% FPR",
        "AI viết lại (P)",
        "R_GIPS_repr %",
        "p vs R04",
    ]
    abl_rows = []
    abl_plot = []
    for rid, label in ABLATION_RUNS:
        d = load_run(rid)
        if d is None:
            continue
        t = d["test_unseen_mean"]
        p_rec = (d.get("ai_breakdown") or {}).get("ai_paraphrased_recall", 0.0)
        f1_st = seed_stat(runs_dir / rid, lambda x: x["test_unseen_mean"]["macro_f1"])
        p_st = seed_stat(
            runs_dir / rid, lambda x: (x.get("ai_breakdown") or {}).get("ai_paraphrased_recall")
        )
        repr_val = r04_repr if rid == "R04" else d.get("r_gips_repr_retained")
        boot = bootstrap_pair(rid, "R04") if rid != "R04" else None
        p_str = "--" if boot is None else f"{boot['p_value']:.4f}"
        abl_rows.append(
            [
                f"{rid} {label}",
                f"{t['macro_f1']:.4f}",
                fmt_stat(f1_st),
                f"{t['auroc']:.4f}",
                f"{t['tpr_at_1pct_fpr']:.4f}",
                f"{p_rec:.4f}",
                "--" if repr_val is None else f"{repr_val:.2f}",
                p_str,
            ]
        )
        abl_plot.append((rid, label, f1_st, p_st, repr_val, t["macro_f1"], t["tpr_at_1pct_fpr"]))
    write_md_and_tex(
        out_dir,
        "PAPER_ABLATION_TABLE",
        "Ablation Study — Part A: Component Ablation of GIPS-PairPhoBERT",
        abl_header,
        abl_rows,
        "lrrrrrrr",
    )
    peft_md = [
        "\n## Part B: PEFT Parameter-Efficiency Survey (`R06–R15`, Frozen Backbone)\n\n",
        "| Run | Params | Unseen F1 | 3-Seed F1 | AUROC | Human Acc | TPR@5% FPR | R_GIPS % |\n",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    ]
    for rid, label in PEFT_RUNS:
        d = load_run(rid)
        if d is None:
            continue
        t = d["test_unseen_mean"]
        params = d.get("trainable_parameters")
        ps = f"{params:,}" if isinstance(params, int) else "--"
        rg = d.get("r_gips_retained")
        f1_st = seed_stat(runs_dir / rid, lambda x: x["test_unseen_mean"]["macro_f1"])
        peft_md.append(
            f"| {rid} {label} | {ps} | {t['macro_f1']:.4f} | {fmt_stat(f1_st)} | "
            f"{t['auroc']:.4f} | {t['human_acc']:.4f} | {t['tpr_at_5pct_fpr']:.4f} | "
            f"{'--' if rg is None else f'{rg:.2f}'} |\n"
        )
    with (out_dir / "PAPER_ABLATION_TABLE.md").open("a", encoding="utf-8") as fh:
        fh.writelines(peft_md)

    # 3. PAPER_LOW_DIVERSITY_OOD (3 folds 2-Seen -> 9-Unseen + Boundary Audit)
    ld_root = RESULTS / "low_diversity_2seen"
    ld_header = ["Fold / Model", "Unseen F1", "AUROC", "Human Acc", "TPR@1% FPR", "AI viết lại (P)", "R_GIPS_repr %"]
    ld_rows = []
    ld_means = {m: [] for m in ("svm", "phobert_ft", "gips_pair_phobert")}
    fold_boot = []
    model_names_pretty = {
        "svm": "TF-IDF + SVM",
        "phobert_ft": "PhoBERT-v2",
        "gips_pair_phobert": "GIPS-PairPhoBERT",
    }
    fold_plot_data = {}
    for fold_key, fold_label in LOW_DIV_FOLDS:
        fold_plot_data[fold_key] = {}
        for m in ("svm", "phobert_ft", "gips_pair_phobert"):
            sp = ld_root / fold_key / m / "eval_summary.json"
            if not sp.is_file():
                continue
            d = read_json(sp)
            t = d["test_unseen_mean"]
            p_rec = (d.get("ai_breakdown") or {}).get("ai_paraphrased_recall", 0.0)
            rr = d.get("r_gips_repr_retained")
            ld_means[m].append((t["macro_f1"], t["auroc"], t["human_acc"], t["tpr_at_1pct_fpr"], p_rec, rr))
            fold_plot_data[fold_key][m] = (t["macro_f1"], p_rec)
            ld_rows.append(
                [
                    f"{fold_label} — {model_names_pretty[m]}",
                    f"{t['macro_f1']:.4f}",
                    f"{t['auroc']:.4f}",
                    f"{t['human_acc']:.4f}",
                    f"{t['tpr_at_1pct_fpr']:.4f}",
                    f"{p_rec:.4f}",
                    "--" if rr is None else f"{rr:.2f}",
                ]
            )
        p_ours = ld_root / fold_key / "gips_pair_phobert" / "test_scores.npy"
        p_ft = ld_root / fold_key / "phobert_ft" / "test_scores.npy"
        d_ours_p = ld_root / fold_key / "gips_pair_phobert" / "eval_summary.json"
        d_ft_p = ld_root / fold_key / "phobert_ft" / "eval_summary.json"
        if p_ours.is_file() and p_ft.is_file() and d_ours_p.is_file() and d_ft_p.is_file():
            d_o, d_f = read_json(d_ours_p), read_json(d_ft_p)
            res = document_cluster_bootstrap(
                doc_ids,
                labels,
                models_col,
                np.load(p_ours),
                np.load(p_ft),
                threshold_a=float(d_o.get("decision_threshold", 0.0)),
                threshold_b=float(d_f.get("decision_threshold", 0.0)),
            )
            fold_boot.append((fold_label, res))
    for m in ("svm", "phobert_ft", "gips_pair_phobert"):
        vals = ld_means[m]
        if not vals:
            continue
        arr = np.array([[v[i] for i in range(5)] for v in vals], dtype=float)
        rr_vals = [v[5] for v in vals if v[5] is not None]
        ld_rows.append(
            [
                f"**3-Fold Mean — {model_names_pretty[m]}**",
                *(
                    f"{arr[:, i].mean():.4f} ± {arr[:, i].std(ddof=1):.4f}"
                    if len(vals) > 1
                    else f"{arr[:, i].mean():.4f}"
                    for i in range(5)
                ),
                f"{np.mean(rr_vals):.2f}" if rr_vals else "--",
            ]
        )
    write_md_and_tex(
        out_dir,
        "PAPER_LOW_DIVERSITY_OOD",
        "Low-Diversity OOD Audit (2-Seen → 9-Unseen LLMs) & Boundary Limits",
        ld_header,
        ld_rows,
        "lrrrrrr",
    )
    tail_md = []
    if fold_boot:
        tail_md.extend(
            [
                "\n## Per-Fold Cluster Bootstrap (`GIPS-PairPhoBERT` vs `PhoBERT-v2`, 37 Test Docs)\n\n",
                "| Fold | Δ Unseen F1 | 95% CI | Two-sided p-value |\n",
                "| --- | ---: | ---: | ---: |\n",
            ]
        )
        for fl, res in fold_boot:
            tail_md.append(
                f"| {fl} | {res['delta_observed']:+.4f} | "
                f"[{res['ci_95'][0]:+.4f}, {res['ci_95'][1]:+.4f}] | {res['p_value']:.4f} |\n"
            )
    tail_md.extend(
        [
            "\n## Real-World Boundary Audit (6 Main Models)\n\n",
            "| Model | Stress p_light AI Recall | Non-CS Human Acc |\n",
            "| --- | ---: | ---: |\n",
        ]
    )
    for rid, label in MAIN_RUNS:
        d = main_data.get(rid)
        if d is None:
            continue
        tail_md.append(
            f"| {rid} {label} | {d['stress_test_p_light']['ai_recall']:.4f} | "
            f"{d['non_cs_ood']['human_acc']:.4f} |\n"
        )
    with (out_dir / "PAPER_LOW_DIVERSITY_OOD.md").open("a", encoding="utf-8") as fh:
        fh.writelines(tail_md)

    # --- Figure 1: Main progression (6 models x 3 headline metrics) ---
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(10.5, 5.5), layout="constrained")
    x = np.arange(len(main_raw))
    w = 0.25
    series = [
        ("Unseen F1", [r[2][0] for r in main_raw], COLORS[3]),
        ("TPR@1% FPR", [r[2][3] for r in main_raw], COLORS[1]),
        ("Paraphrase Recall (P)", [r[2][4] for r in main_raw], COLORS[2]),
    ]
    for k, (sname, vals, color) in enumerate(series):
        bars = ax.bar(
            x + (k - 1) * w,
            vals,
            w * 0.94,
            label=sname,
            color=color,
            edgecolor="white",
            linewidth=0.6,
        )
        for b, v in zip(bars, vals):
            ax.text(
                b.get_x() + b.get_width() / 2,
                v + 0.012,
                f"{v:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                rotation=90,
                color="#1E293B",
            )
    ax.set_xticks(x, [f"{r[0]}\n{r[1]}" for r in main_raw], fontsize=8.8)
    ax.set_ylim(0.35, 1.12)
    ax.set_ylabel("Score (9 Unseen LLMs)")
    ax.set_title(
        "Main Benchmark Progression: Paraphrase & Low-FPR Gap Closed by GIPS-PairPhoBERT",
        fontweight="bold",
        pad=10,
    )
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        frameon=False,
        ncol=3,
        fontsize=9.2,
    )
    save_fig(fig, fig_dir, "fig1_main_progression")

    # --- Figure 2: Component ablation + R_GIPS_repr scatter ---
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.2, 5.2), layout="constrained")
    xa = np.arange(len(abl_plot))
    f1_means = [a[2]["mean"] for a in abl_plot]
    f1_stds = [a[2]["std"] for a in abl_plot]
    p_means = [a[3]["mean"] for a in abl_plot]
    p_stds = [a[3]["std"] for a in abl_plot]
    left.bar(
        xa - 0.19,
        f1_means,
        0.36,
        yerr=f1_stds,
        capsize=4,
        label="Unseen F1 (3-seed)",
        color=COLORS[3],
        alpha=0.92,
    )
    left.bar(
        xa + 0.19,
        p_means,
        0.36,
        yerr=p_stds,
        capsize=4,
        label="Paraphrase Recall P (3-seed)",
        color=COLORS[2],
        alpha=0.92,
    )
    for i in range(len(abl_plot)):
        left.text(
            xa[i] - 0.19,
            f1_means[i] + f1_stds[i] + 0.008,
            f"{f1_means[i]:.3f}",
            ha="center",
            va="bottom",
            fontsize=7.6,
        )
        left.text(
            xa[i] + 0.19,
            p_means[i] + p_stds[i] + 0.008,
            f"{p_means[i]:.3f}",
            ha="center",
            va="bottom",
            fontsize=7.6,
        )
    left.set_xticks(xa, [f"{a[0]}\n{a[1].split(' (')[0]}" for a in abl_plot], fontsize=8.3)
    ymin = max(0.0, min(p_means) - 0.08)
    left.set_ylim(ymin, 1.04)
    left.set_ylabel("Score (mean ± std, 3 seeds)")
    left.set_title("(a) Component Ablation on 9 Unseen LLMs", fontweight="bold", pad=10)
    left.grid(axis="y", alpha=0.25, linestyle="--")
    left.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        frameon=False,
        ncol=2,
        fontsize=8.6,
    )

    valid_repr = [a for a in abl_plot if a[4] is not None]
    if valid_repr:
        rx = [a[4] for a in valid_repr]
        ry_f1 = [a[5] for a in valid_repr]
        ry_tpr = [a[6] for a in valid_repr]
        right.scatter(rx, ry_f1, s=85, color=COLORS[3], label="Unseen F1 (best-dev)", zorder=3)
        right.scatter(
            rx, ry_tpr, s=85, marker="s", color=COLORS[1], label="TPR@1% FPR (best-dev)", zorder=3
        )
        # Explicit non-overlapping offsets (dx, dy, ha) keyed by run ID
        f1_offsets = {
            "R04": (-10, -16, "center"),
            "R16a": (10, 9, "center"),
            "R16b": (-10, -16, "center"),
            "R16": (10, 9, "center"),
        }
        tpr_offsets = {
            "R04": (10, 8, "center"),
            "R16a": (-10, -15, "center"),
            "R16b": (-10, -15, "center"),
            "R16": (10, 8, "center"),
        }
        for a in valid_repr:
            rid = a[0]
            fx, fy, fha = f1_offsets.get(rid, (0, 8, "center"))
            tx, ty, tha = tpr_offsets.get(rid, (0, -14, "center"))
            right.annotate(
                f"{rid} ({a[5]:.3f})",
                (a[4], a[5]),
                xytext=(fx, fy),
                textcoords="offset points",
                ha=fha,
                fontsize=7.6,
                color=COLORS[3],
            )
            right.annotate(
                f"{rid} ({a[6]:.3f})",
                (a[4], a[6]),
                xytext=(tx, ty),
                textcoords="offset points",
                ha=tha,
                fontsize=7.6,
                color=COLORS[1],
            )
        right.set_xlim(-12, 118)
        right.set_ylim(0.84, 0.985)
        right.set_xlabel("Output-Space GIPS Energy Retained $R_{\\mathrm{GIPS}}^{\\mathrm{repr}}$ (%)")
        right.set_ylabel("Score (9 Unseen LLMs)")
        right.set_title("(b) Consensus Subspace Alignment vs. Safety", fontweight="bold", pad=10)
        right.grid(alpha=0.25, linestyle="--")
        right.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.17),
            frameon=False,
            ncol=2,
            fontsize=8.6,
        )
    save_fig(fig, fig_dir, "fig2_ablation_and_stability")

    # --- Figure 3: Low-Diversity 2-Seen -> 9-Unseen OOD ---
    fig, (ax_f1, ax_p) = plt.subplots(1, 2, figsize=(12.2, 5.3), layout="constrained")
    fold_labels_short = [
        "Fold 1\n(DeepSeek+Llama)",
        "Fold 2\n(GLM-4+GPT)",
        "Fold 3\n(Llama+Phi)",
        "3-Fold\nMean",
    ]
    xf = np.arange(4)
    w = 0.25
    for idx_m, (m, mlabel, col) in enumerate(
        (
            ("svm", "TF-IDF + SVM", COLORS[0]),
            ("phobert_ft", "PhoBERT-v2", COLORS[2]),
            ("gips_pair_phobert", "GIPS-PairPhoBERT (Ours)", COLORS[3]),
        )
    ):
        f1_vals = [fold_plot_data[fk][m][0] for fk, _ in LOW_DIV_FOLDS if m in fold_plot_data[fk]]
        p_vals = [fold_plot_data[fk][m][1] for fk, _ in LOW_DIV_FOLDS if m in fold_plot_data[fk]]
        if len(f1_vals) == 3:
            f1_vals.append(float(np.mean(f1_vals)))
            p_vals.append(float(np.mean(p_vals)))
        else:
            continue
        b1 = ax_f1.bar(xf + (idx_m - 1) * w, f1_vals, w * 0.94, label=mlabel, color=col)
        b2 = ax_p.bar(xf + (idx_m - 1) * w, p_vals, w * 0.94, label=mlabel, color=col)
        for b, v in zip(b1, f1_vals):
            ax_f1.text(
                b.get_x() + b.get_width() / 2,
                v + 0.008,
                f"{v:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                rotation=90,
            )
        for b, v in zip(b2, p_vals):
            ax_p.text(
                b.get_x() + b.get_width() / 2,
                v + 0.015,
                f"{v:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                rotation=90,
            )
    ax_f1.set_xticks(xf, fold_labels_short, fontsize=8.3)
    ax_p.set_xticks(xf, fold_labels_short, fontsize=8.3)
    ax_f1.set_ylim(0.68, 1.05)
    ax_p.set_ylim(0.20, 1.05)
    ax_f1.set_ylabel("Unseen Test Macro-F1")
    ax_p.set_ylabel("Unseen Paraphrase Recall (P)")
    ax_f1.set_title("(a) 2-Seen → 9-Unseen Macro-F1", fontweight="bold", pad=10)
    ax_p.set_title("(b) 2-Seen → 9-Unseen Paraphrase Recall (P)", fontweight="bold", pad=10)
    for ax in (ax_f1, ax_p):
        ax.axvline(2.5, color="#64748B", linestyle=":", linewidth=1.2)
        ax.grid(axis="y", alpha=0.25, linestyle="--")
    handles, labels_leg = ax_f1.get_legend_handles_labels()
    fig.legend(
        handles,
        labels_leg,
        loc="outside lower center",
        ncol=3,
        frameon=False,
        fontsize=9.2,
    )
    save_fig(fig, fig_dir, "fig3_low_diversity_2seen_ood")
    print(f"Saved paper_v3 tables & figures under {out_dir}", flush=True)


if __name__ == "__main__":
    main()
