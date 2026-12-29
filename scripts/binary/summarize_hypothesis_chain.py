"""Render A1-A4 from measured summaries only."""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.binary import DATA, RESULTS
from src.binary.dataset import read_jsonl
from src.binary.evaluator import document_cluster_bootstrap
from src.binary.models import BACKBONES, RUNS

LABELS = {
    "R01": "TF-IDF + SVM",
    "R02": "TextCNN",
    "R03": "BiLSTM",
    "R04": "PhoBERT FT",
    "R05": "Hybrid PhoBERT",
    "R06": "PhoBERT DoRA",
    "R07": "XLM-R DoRA",
    "R08": "PhoBERT GIPS-Hard",
    "R09": "XLM-R GIPS-Hard",
    "R10": "PhoBERT Random",
    "R11": "XLM-R Random",
    "R12": "PhoBERT GIPS-Soft",
    "R13": "XLM-R GIPS-Soft",
    "R14": "Hybrid + PhoBERT GIPS-Soft",
    "R15": "Hybrid + XLM-R GIPS-Soft",
}
COLORS = ("#146B73", "#B7572E")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


BOOTSTRAP_PAIRS = (
    ("R08", "R06"),
    ("R08", "R05"),
    ("R09", "R07"),
    ("R08", "R01"),
    ("R09", "R01"),
    ("R08", "R10"),
    ("R09", "R11"),
    ("R12", "R06"),
    ("R13", "R07"),
    ("R14", "R05"),
    ("R14", "R06"),
    ("R15", "R05"),
    ("R15", "R07"),
    ("R15", "R01"),
    ("R14", "R01"),
    ("R12", "R08"),
    ("R13", "R09"),
)


def summarize_seeds(root, runs):
    """Aggregate all seed_* summaries across available runs + paired t-tests & cluster bootstrap."""
    from scipy.stats import ttest_rel

    all_metrics = {}
    for key in runs:
        seed_paths = sorted((root / "runs" / key).glob("seed_*/eval_summary.json"))
        replicas = [read(path) for path in seed_paths] if seed_paths else [runs[key]]
        by_seed = {int(r["seed"]): r for r in replicas}
        all_metrics[key] = by_seed

    summary = {"stability": {}, "paired_ttests": {}, "cluster_bootstrap": {}}
    stab_rows = []
    for key, by_seed in all_metrics.items():
        label = LABELS[key]
        recs = list(by_seed.values())

        def stat(vals):
            vals = [v for v in vals if v is not None]
            if not vals:
                return None
            return {
                "n": len(vals),
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            }

        entry = {
            "seeds": sorted(by_seed.keys()),
            "best_dev_seed": runs[key]["seed"],
            "unseen_test_f1": stat([r["test_unseen_mean"]["macro_f1"] for r in recs]),
            "human_acc": stat([r["test_unseen_mean"]["human_acc"] for r in recs]),
            "tpr_at_1pct_fpr": stat([r["test_unseen_mean"]["tpr_at_1pct_fpr"] for r in recs]),
            "tpr_at_5pct_fpr": stat([r["test_unseen_mean"]["tpr_at_5pct_fpr"] for r in recs]),
            "ai_paraphrased_recall": stat(
                [(r.get("ai_breakdown") or {}).get("ai_paraphrased_recall") for r in recs]
            ),
        }
        summary["stability"][key] = entry

        def fmt(s):
            if s is None:
                return "--"
            return f"{s['mean']:.4f}" if s["n"] == 1 else f"{s['mean']:.4f} ± {s['std']:.4f}"

        stab_rows.append(
            [
                f"{key} {label}",
                str(entry["seeds"]),
                str(entry["best_dev_seed"]),
                fmt(entry["unseen_test_f1"]),
                fmt(entry["human_acc"]),
                fmt(entry["tpr_at_1pct_fpr"]),
                fmt(entry["tpr_at_5pct_fpr"]),
                fmt(entry["ai_paraphrased_recall"]),
            ]
        )

    for a_key, b_key in BOOTSTRAP_PAIRS:
        if a_key not in all_metrics or b_key not in all_metrics:
            continue
        shared = sorted(all_metrics[a_key].keys() & all_metrics[b_key].keys())
        if len(shared) >= 2:
            a = [all_metrics[a_key][s]["test_unseen_mean"]["macro_f1"] for s in shared]
            b = [all_metrics[b_key][s]["test_unseen_mean"]["macro_f1"] for s in shared]
            delta = np.subtract(a, b)
            summary["paired_ttests"][f"{a_key}_vs_{b_key}"] = {
                "seeds": shared,
                "mean_difference": float(delta.mean()),
                "paired_t_pvalue": float(ttest_rel(a, b).pvalue) if delta.std() > 0 else None,
            }

    test_path = DATA / "test.jsonl"
    boot_rows = []
    if test_path.is_file():
        test_rows = list(read_jsonl(test_path))
        doc_ids = [r["document_id"] for r in test_rows]
        labels = [r["label"] for r in test_rows]
        models = [r.get("model_name") for r in test_rows]
        for a_key, b_key in BOOTSTRAP_PAIRS:
            pa = root / "runs" / a_key / "test_scores.npy"
            pb = root / "runs" / b_key / "test_scores.npy"
            if pa.is_file() and pb.is_file():
                sa = np.load(pa)
                sb = np.load(pb)
                if len(sa) == len(test_rows) and len(sb) == len(test_rows):
                    ta = float(runs[a_key].get("decision_threshold", 0.0))
                    tb = float(runs[b_key].get("decision_threshold", 0.0))
                    res = document_cluster_bootstrap(
                        doc_ids, labels, models, sa, sb, threshold_a=ta, threshold_b=tb
                    )
                    summary["cluster_bootstrap"][f"{a_key}_vs_{b_key}"] = res
                    boot_rows.append(
                        [
                            f"{a_key} vs {b_key}",
                            f"{res['delta_observed']:+.4f}",
                            f"[{res['ci_95'][0]:+.4f}, {res['ci_95'][1]:+.4f}]",
                            f"{res['p_value']:.4f}",
                            str(res["n_clusters"]),
                        ]
                    )

    (root / "seed_summary.json").write_text(
        json.dumps(summary, allow_nan=False, indent=2), encoding="utf-8"
    )
    lines = [
        "# Multi-Seed Stability & Document-Cluster Significance\n",
        "\n## Stability (`mean ± std` across available seeds)\n\n",
        "| Run | Seeds | Best Dev Seed | Unseen Test F1 | Human Acc | TPR@1% FPR | TPR@5% FPR | AI viết lại (P) |\n",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    ]
    lines.extend("| " + " | ".join(r) + " |\n" for r in stab_rows)
    if boot_rows:
        lines.extend(
            [
                "\n## Document-Cluster Paired Bootstrap (`10,000` resamples, Best-Dev Seed)\n\n",
                "| Comparison | Δ Unseen F1 | 95% CI | Two-sided p-value | Test Docs |\n",
                "| --- | ---: | ---: | ---: | ---: |\n",
            ]
        )
        lines.extend("| " + " | ".join(r) + " |\n" for r in boot_rows)
    (root / "STABILITY_AND_SIGNIFICANCE.md").write_text("".join(lines), encoding="utf-8")


def table(root, runs):
    header = [
        "Run",
        "Seed",
        "Thresh",
        "Seen Dev F1",
        "Unseen Test F1",
        "Δ OOD Drop",
        "Unseen Acc",
        "Human Acc",
        "TPR@1% FPR",
        "TPR@5% FPR",
        "R_GIPS %",
    ]
    rows = []
    for key, run in runs.items():
        label = LABELS[key]
        test = run["test_unseen_mean"]
        values = [
            run["dev_seen"]["macro_f1"],
            test["macro_f1"],
            run["seen_to_unseen_drop"],
            test["accuracy"],
            test["human_acc"],
            test["tpr_at_1pct_fpr"],
            test["tpr_at_5pct_fpr"],
        ]
        retained = run["r_gips_retained"]
        th = float(run.get("decision_threshold", 0.0))
        rows.append(
            [
                f"{key} {label}",
                str(run["seed"]),
                f"{th:+.3f}",
                *(f"{v:.4f}" for v in values),
                "--" if retained is None else f"{retained:.2f}",
            ]
        )
    lines = [header, ["---"] + ["---:"] * 10, *rows]
    (root / "MAIN_TABLE.md").write_text(
        "".join("| " + " | ".join(row) + " |\n" for row in lines), encoding="utf-8"
    )
    latex = ["\\begin{tabular}{lrrrrrrrrrr}", "\\hline"]
    for row in [header, *rows]:
        line = " & ".join(row).replace("Δ", r"$\Delta$").replace("R_GIPS", r"$R_{\mathrm{GIPS}}$")
        latex.append(line.replace("%", r"\%") + r" \\")
        if row == header:
            latex.append("\\hline")
    latex.extend(["\\hline", "\\end{tabular}"])
    (root / "MAIN_TABLE.tex").write_text("\n".join(latex) + "\n", encoding="utf-8")


def breakdown_table(root, runs):
    header = [
        "Run",
        "AI viết mới (G)",
        "AI viết lại (P)",
        "AI viết lại vừa (p_med)",
        "TPR@1% FPR",
        "Stress p_light",
        "Non-CS Human Acc",
    ]
    rows = []
    for key, run in runs.items():
        label = LABELS[key]
        bd = run.get("ai_breakdown") or {}
        per_tier = bd.get("per_tier_ai_recall") or {}
        p_med = per_tier.get("p_medium", {}).get("ai_recall")
        vals = [
            bd.get("ai_generated_recall"),
            bd.get("ai_paraphrased_recall"),
            p_med,
            run["test_unseen_mean"].get("tpr_at_1pct_fpr"),
            run["stress_test_p_light"].get("ai_recall"),
            run["non_cs_ood"].get("human_acc"),
        ]
        rows.append([f"{key} {label}", *("--" if v is None else f"{v:.4f}" for v in vals)])
    lines = [header, ["---"] + ["---:"] * 6, *rows]
    (root / "AI_BREAKDOWN_TABLE.md").write_text(
        "".join("| " + " | ".join(row) + " |\n" for row in lines), encoding="utf-8"
    )


def save(fig, folder, name):
    for ext in ("pdf", "png"):
        fig.savefig(folder / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main(root=RESULTS):
    runs = {
        k: read(root / "runs" / k / "eval_summary.json")
        for k in RUNS
        if (root / "runs" / k / "eval_summary.json").is_file()
    }
    if not runs:
        raise FileNotFoundError(f"No eval_summary.json files found under {root / 'runs'}")
    probes = {k: read(root / f"geometry_probe_{k}.json") for k in BACKBONES}
    first_run = next(iter(runs.values()))
    generators = sorted(first_run["per_generator_ood"])
    if len(generators) != 9:
        raise ValueError("Expected nine Test generators")
    names = [g.split("/")[-1] for g in generators]
    folder = root / "figures"
    folder.mkdir(exist_ok=True)
    table(root, runs)
    breakdown_table(root, runs)
    summarize_seeds(root, runs)
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    y = np.arange(len(names))
    for i, (key, probe) in enumerate(probes.items()):
        values = [probe["per_generator"][g]["enrichment"] for g in generators]
        ax.barh(y + (i - 0.5) * 0.39, values, 0.38, color=COLORS[i], label=BACKBONES[key])
    ax.axvline(1, color="black", ls="--", label="Random (r/D)")
    ax.set(
        yticks=y,
        yticklabels=names,
        xlabel="Captured energy relative to random (×)",
        title="A1   Frozen Train subspaces on unseen generators",
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncols=3, fontsize=8)
    save(fig, folder, "fig1_a1_geometry_probe")

    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    seen = [r["dev_seen"]["macro_f1"] for r in runs.values()]
    unseen = [r["test_unseen_mean"]["macro_f1"] for r in runs.values()]
    x = np.arange(len(runs))
    left.bar(x - 0.2, seen, 0.4, label="Seen Dev", color=COLORS[0])
    left.bar(x + 0.2, unseen, 0.4, label="Unseen Test", color=COLORS[1])
    left.set(
        xticks=x,
        xticklabels=list(runs),
        ylim=(0, 1.12),
        ylabel="Macro-F1",
        title="A2   Generalization by run",
    )
    left.legend(ncols=2, loc="upper center")
    for i, (key, run) in enumerate(runs.items()):
        retention = run["r_gips_retained"]
        if retention is not None:
            color = COLORS[int(run["backbone"] == "xlmr")]
            right.scatter(retention, unseen[i], color=color, s=55)
            right.annotate(
                key,
                (retention, unseen[i]),
                xytext=(0, 7 if i % 2 else -14),
                textcoords="offset points",
                ha="center",
                color=color,
            )
    right.margins(y=0.2)
    right.set(
        xlim=(-6, 106),
        xlabel="GIPS energy retained (%)",
        ylabel="Unseen Test macro-F1",
        title="A3   Update alignment and generalization",
    )
    save(fig, folder, "fig2_a2_a3_seen_vs_unseen_and_drift")

    audit = [
        [
            *(r["per_generator_ood"][g]["macro_f1"] for g in generators),
            r["stress_test_p_light"]["ai_recall"],
            r["non_cs_ood"]["human_acc"],
        ]
        for r in runs.values()
    ]
    fig, ax = plt.subplots(figsize=(11, 7), layout="constrained")
    im = ax.imshow(audit, vmin=0, vmax=1, cmap="viridis", aspect="auto")
    ax.set_yticks(x, runs.keys())
    ax.set_xticks(
        range(11), names + ["Light AI recall", "Non-CS Human acc."], rotation=40, ha="right"
    )
    ax.axvline(8.5, color="white", linewidth=2)
    for (i, j), value in np.ndenumerate(audit):
        ax.text(
            j,
            i,
            f"{value:.2f}",
            ha="center",
            va="center",
            color="black" if value > 0.55 else "white",
        )
    ax.set_title("A4   Unseen generator macro-F1 and boundary tests")
    fig.colorbar(im, ax=ax, shrink=0.8)
    save(fig, folder, "fig3_a4_boundary_audit")


if __name__ == "__main__":
    main()
