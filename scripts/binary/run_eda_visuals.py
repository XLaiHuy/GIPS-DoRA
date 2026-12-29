"""Architecture-driving visual EDA on data/binary_v1/ (CPU-only, read-only on data)."""

import json
import re
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.binary import OOD, RESULTS, SPLITS, STRESS
from src.binary.dataset import load_groups

OUT_DIR = RESULTS / "eda"
MARKERS = (
    "tuy nhiên",
    "bên cạnh đó",
    "ngoài ra",
    "do đó",
    "vì vậy",
    "nhìn chung",
    "tóm lại",
    "đồng thời",
    "cụ thể",
    "đáng chú ý",
    "hơn nữa",
    "trong bối cảnh",
    "nhằm",
    "đảm bảo",
    "tối ưu",
)
FEAT_NAMES = (
    "Mean sent. len\n(words)",
    "Sent. len Std\n(burstiness)",
    "Lexical TTR\n(unique/total)",
    "Comma density\n(per 100w)",
    "AI discourse\nmarkers (/100w)",
    "Digit/symbol\nrate (/100w)",
)
SENT_SPLIT_RE = re.compile(r"[.!?]+(?:\s+|$)")
SYMBOL_RE = re.compile(r"[0-9+\-*/=<>%()\[\]{}]")

PALETTE = {
    "human": "#334155",
    "g_independent": "#1D4ED8",
    "p_heavy": "#0F766E",
    "p_medium": "#D97706",
    "p_light": "#DC2626",
    "non_cs": "#7C3AED",
}


def stylometric_features(text: str) -> np.ndarray:
    words = text.split()
    n_words = max(len(words), 1)
    sents = [s.strip() for s in SENT_SPLIT_RE.split(text) if s.strip()]
    slens = [len(s.split()) for s in sents] if sents else [n_words]
    mean_slen = float(np.mean(slens))
    std_slen = float(np.std(slens)) if len(slens) > 1 else 0.0
    lower_words = [w.lower().strip(".,;:!?\"'()") for w in words]
    ttr = len(set(lower_words)) / n_words
    commas = text.count(",") * 100.0 / n_words
    lower_text = " " + text.lower() + " "
    marker_hits = sum(lower_text.count(m) for m in MARKERS) * 100.0 / n_words
    sym_hits = len(SYMBOL_RE.findall(text)) * 100.0 / n_words
    return np.array([mean_slen, std_slen, ttr, commas, marker_hits, sym_hits], dtype=np.float64)


def word_jaccard(a: str, b: str) -> float:
    sa, sb = set(a.lower().split()), set(b.lower().split())
    return len(sa & sb) / max(len(sa | sb), 1)


def short_llm(name: str) -> str:
    return name.split("/")[-1]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
        }
    )

    groups = load_groups()
    train, dev, test = groups["train"], groups["dev"], groups["test"]
    stress_test = [r for r in groups[STRESS] if r["split"] == "test"]
    non_cs = groups[OOD]

    # Lookup all human passages across splits for Jaccard edit distance
    humans_all = {
        r["passage_id"]: r["text"]
        for sp in SPLITS
        for r in groups[sp]
        if not r["label"]
    }

    metrics = {}

    # ------------------------------------------------------------------
    # EDA 1: Split composition, class imbalance & Seen vs Unseen LLMs
    # ------------------------------------------------------------------
    split_defs = [
        ("Train\n(294 docs)", train),
        ("Dev Seen\n(39 docs)", dev),
        ("Test Unseen\n(37 docs)", test),
        ("Stress p_light\n(test only)", stress_test),
        ("Non-CS OOD\n(9 docs)", non_cs),
    ]
    tiers = ("human", "g_independent", "p_heavy", "p_medium", "p_light")
    tier_labels = {
        "human": "Human",
        "g_independent": "AI Generated (G)",
        "p_heavy": "AI Paraphrase (P_heavy)",
        "p_medium": "AI Paraphrase (P_medium)",
        "p_light": "Stress Light Edit (p_light)",
    }
    comp = {}
    for sname, rows in split_defs:
        c = Counter()
        for r in rows:
            if not r["label"]:
                c["human"] += 1
            else:
                c[r.get("intervention_type", "unknown")] += 1
        comp[sname] = {t: c[t] for t in tiers}
    metrics["split_composition"] = {k.replace("\n", " "): v for k, v in comp.items()}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4), layout="constrained")
    x = np.arange(len(split_defs))
    bottom = np.zeros(len(split_defs))
    for t in tiers:
        vals = np.array([comp[sn][t] for sn, _ in split_defs], dtype=float)
        if vals.sum() == 0:
            continue
        ax1.bar(x, vals, width=0.62, bottom=bottom, label=tier_labels[t], color=PALETTE[t], edgecolor="white", linewidth=0.6)
        for i, v in enumerate(vals):
            if v >= 950:
                ax1.text(x[i], bottom[i] + v / 2, f"{int(v):,}", ha="center", va="center", color="white", fontsize=7.2, fontweight="bold")
        bottom += vals
    for i, tot in enumerate(bottom):
        ax1.text(x[i], tot + 320, f"n={int(tot):,}", ha="center", va="bottom", fontsize=7.6, color="#1E293B")
    ax1.set_xticks(x, [sn for sn, _ in split_defs], fontsize=8.4)
    ax1.set_ylabel("Number of passages")
    ax1.set_ylim(0, bottom.max() * 1.13)
    ax1.set_title("(a) Dataset Composition & Train→Test Ratio Shift", fontweight="bold", pad=10)
    ax1.grid(axis="y", alpha=0.25, linestyle="--")
    ax1.legend(loc="upper right", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.92)

    seen_counts = Counter(r["model_name"] for r in train if r["label"])
    unseen_counts = Counter(r["model_name"] for r in test if r["label"])
    llm_items = [(short_llm(k), v, "Seen (Train)") for k, v in sorted(seen_counts.items(), key=lambda kv: kv[1])]
    llm_items += [(short_llm(k), v, "Unseen (Test)") for k, v in sorted(unseen_counts.items(), key=lambda kv: kv[1])]
    y_llm = np.arange(len(llm_items))
    bar_colors = ["#0F766E" if grp.startswith("Seen") else "#B45309" for _, _, grp in llm_items]
    ax2.barh(y_llm, [v for _, v, _ in llm_items], color=bar_colors, height=0.68, edgecolor="white")
    for i, (_, v, _) in enumerate(llm_items):
        ax2.text(v + 28, y_llm[i], f"{v:,}", va="center", fontsize=7.6, color="#1E293B")
    ax2.axhline(len(seen_counts) - 0.5, color="#475569", linestyle=":", linewidth=1.2)
    ax2.text(max(v for _, v, _ in llm_items) * 0.99, len(seen_counts) - 0.72, "5 Seen LLMs", ha="right", va="top", fontsize=7.8, color="#0F766E", fontweight="bold")
    ax2.text(max(v for _, v, _ in llm_items) * 0.99, len(seen_counts) - 0.28, "9 Unseen LLMs", ha="right", va="bottom", fontsize=7.8, color="#B45309", fontweight="bold")
    ax2.set_yticks(y_llm, [nm for nm, _, _ in llm_items], fontsize=7.9)
    ax2.set_xlim(0, max(v for _, v, _ in llm_items) * 1.18)
    ax2.set_xlabel("AI passages (Train for Seen, Test for Unseen)")
    ax2.set_title("(b) Zero-Overlap Generator Split (5 Seen vs 9 Unseen)", fontweight="bold", pad=10)
    ax2.grid(axis="x", alpha=0.25, linestyle="--")

    fig.savefig(OUT_DIR / "eda_1_composition_and_imbalance.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # EDA 2: Word-count distributions & Jaccard edit-distance spectrum
    # ------------------------------------------------------------------
    wc_groups = [
        ("Human\n(Test)", [r["word_count"] for r in test if not r["label"]], PALETTE["human"]),
        ("G\n(Generated)", [r["word_count"] for r in test if r.get("intervention_type") == "g_independent"], PALETTE["g_independent"]),
        ("P_heavy", [r["word_count"] for r in test if r.get("intervention_type") == "p_heavy"], PALETTE["p_heavy"]),
        ("P_medium", [r["word_count"] for r in test if r.get("intervention_type") == "p_medium"], PALETTE["p_medium"]),
        ("p_light\n(Stress)", [r["word_count"] for r in stress_test], PALETTE["p_light"]),
        ("Non-CS\n(OOD)", [r["word_count"] for r in non_cs], PALETTE["non_cs"]),
    ]
    metrics["word_count_medians"] = {k.replace("\n", " "): float(np.median(v)) for k, v, _ in wc_groups}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), layout="constrained")
    parts = ax1.violinplot([v for _, v, _ in wc_groups], showmedians=True, showextrema=False, widths=0.72)
    for body, (_, _, col) in zip(parts["bodies"], wc_groups):
        body.set_facecolor(col)
        body.set_alpha(0.72)
        body.set_edgecolor("white")
    parts["cmedians"].set_color("#0F172A")
    parts["cmedians"].set_linewidth(2.0)
    for i, (_, vals, _) in enumerate(wc_groups, start=1):
        med = float(np.median(vals))
        ax1.text(i, 214, f"med\n{med:.0f}", ha="center", va="bottom", fontsize=7.4, color="#1E293B")
    ax1.set_xticks(range(1, len(wc_groups) + 1), [k for k, _, _ in wc_groups], fontsize=8.3)
    ax1.set_ylabel("Passage length (words, capped at 208)")
    ax1.set_ylim(0, 240)
    ax1.set_title("(a) Length Distribution Across Splits & Tiers", fontweight="bold", pad=10)
    ax1.grid(axis="y", alpha=0.25, linestyle="--")

    jac_groups = [
        ("P_heavy", [r for r in test if r.get("intervention_type") == "p_heavy"], PALETTE["p_heavy"]),
        ("G (Generated)", [r for r in test if r.get("intervention_type") == "g_independent"], PALETTE["g_independent"]),
        ("P_medium", [r for r in test if r.get("intervention_type") == "p_medium"], PALETTE["p_medium"]),
        ("p_light (Stress)", stress_test, PALETTE["p_light"]),
    ]
    jac_stats = {}
    bins = np.linspace(0, 1, 35)
    for label, rows, col in jac_groups:
        sims = np.array(
            [
                word_jaccard(r["text"], humans_all[r["source_passage_id"]])
                for r in rows
                if r.get("source_passage_id") in humans_all
            ]
        )
        jac_stats[label] = {
            "n": int(len(sims)),
            "mean": float(sims.mean()),
            "median": float(np.median(sims)),
            "pct_gt_085": float((sims > 0.85).mean() * 100.0),
        }
        ax2.hist(sims, bins=bins, density=True, alpha=0.45, color=col, edgecolor=col, linewidth=0.7, label=f"{label} (med={np.median(sims):.2f})")
        ax2.axvline(np.median(sims), color=col, linestyle="--", linewidth=1.3)
    ax2.axvline(0.85, color="#111827", linestyle=":", linewidth=1.4)
    ax2.text(0.84, ax2.get_ylim()[1] * 0.96, "0.85 threshold\n(72.7% p_light > 0.85)", ha="right", va="top", fontsize=7.6, color="#111827")
    ax2.set_xlabel("Word-level Jaccard similarity vs. source Human passage")
    ax2.set_ylabel("Density")
    ax2.set_xlim(0.05, 1.02)
    ax2.set_title("(b) Continuous AI Edit Spectrum (Why p_light Is Label Noise)", fontweight="bold", pad=10)
    ax2.grid(axis="y", alpha=0.25, linestyle="--")
    ax2.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.92)
    metrics["jaccard_similarity"] = jac_stats

    fig.savefig(OUT_DIR / "eda_2_length_and_edit_spectrum.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # EDA 3: Stylometric fingerprint & Train-fit tier separability AUROC
    # ------------------------------------------------------------------
    X_stylo_train = np.vstack([stylometric_features(r["text"]) for r in train])
    y_train = np.array([r["label"] for r in train], dtype=int)
    X_stylo_test = np.vstack([stylometric_features(r["text"]) for r in test])
    y_test = np.array([r["label"] for r in test], dtype=int)
    X_stylo_stress = np.vstack([stylometric_features(r["text"]) for r in stress_test])
    X_stylo_noncs = np.vstack([stylometric_features(r["text"]) for r in non_cs])

    h_test_mask = y_test == 0
    h_mu = X_stylo_test[h_test_mask].mean(axis=0)
    h_sd = np.maximum(X_stylo_test[h_test_mask].std(axis=0), 1e-6)

    fp_groups = [
        ("G (Generated)", X_stylo_test[[r.get("intervention_type") == "g_independent" for r in test]], PALETTE["g_independent"]),
        ("P_heavy", X_stylo_test[[r.get("intervention_type") == "p_heavy" for r in test]], PALETTE["p_heavy"]),
        ("P_medium", X_stylo_test[[r.get("intervention_type") == "p_medium" for r in test]], PALETTE["p_medium"]),
        ("p_light (Stress)", X_stylo_stress, PALETTE["p_light"]),
        ("Non-CS Human", X_stylo_noncs, PALETTE["non_cs"]),
    ]
    z_table = {}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), layout="constrained")
    xf = np.arange(len(FEAT_NAMES))
    w = 0.155
    for idx_g, (glabel, Xg, col) in enumerate(fp_groups):
        z = (Xg.mean(axis=0) - h_mu) / h_sd
        z_table[glabel] = {FEAT_NAMES[i].replace("\n", " "): round(float(z[i]), 3) for i in range(len(FEAT_NAMES))}
        ax1.bar(xf + (idx_g - 2) * w, z, width=w * 0.92, label=glabel, color=col, alpha=0.88)
    ax1.axhline(0.0, color="#0F172A", linewidth=1.0)
    ax1.set_xticks(xf, FEAT_NAMES, fontsize=7.8)
    ax1.set_ylabel("Mean z-score relative to Test Human (0 = Human)")
    ax1.set_title("(a) Stylometric Shifts vs. Human Academic Baseline", fontweight="bold", pad=10)
    ax1.grid(axis="y", alpha=0.25, linestyle="--")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=False, fontsize=8.0)
    metrics["stylometric_zscores_vs_human"] = z_table

    # Fit Stylometric LR and TF-IDF LR strictly on Train
    scaler = StandardScaler().fit(X_stylo_train)
    lr_stylo = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
    lr_stylo.fit(scaler.transform(X_stylo_train), y_train)
    s_stylo_test = lr_stylo.decision_function(scaler.transform(X_stylo_test))
    s_stylo_stress = lr_stylo.decision_function(scaler.transform(X_stylo_stress))

    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=60000, lowercase=False, dtype=np.float32)
    X_tf_train = vec.fit_transform([r["text"] for r in train])
    X_tf_test = vec.transform([r["text"] for r in test])
    X_tf_stress = vec.transform([r["text"] for r in stress_test])
    lr_tf = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
    lr_tf.fit(X_tf_train, y_train)
    s_tf_test = lr_tf.decision_function(X_tf_test)
    s_tf_stress = lr_tf.decision_function(X_tf_stress)

    tier_eval = [
        ("H vs G\n(Generated)", [r.get("intervention_type") == "g_independent" for r in test], False),
        ("H vs P_heavy", [r.get("intervention_type") == "p_heavy" for r in test], False),
        ("H vs P_medium", [r.get("intervention_type") == "p_medium" for r in test], False),
        ("H vs p_light\n(Stress)", None, True),
    ]
    auroc_stylo, auroc_tf, tier_names = [], [], []
    tier_metrics = {}
    for tname, mask_list, is_stress in tier_eval:
        if is_stress:
            yt = np.concatenate([np.zeros(h_test_mask.sum()), np.ones(len(stress_test))])
            ps = np.concatenate([s_stylo_test[h_test_mask], s_stylo_stress])
            pt = np.concatenate([s_tf_test[h_test_mask], s_tf_stress])
        else:
            m = h_test_mask | np.array(mask_list)
            yt = y_test[m]
            ps = s_stylo_test[m]
            pt = s_tf_test[m]
        a_s = float(roc_auc_score(yt, ps))
        a_t = float(roc_auc_score(yt, pt))
        auroc_stylo.append(a_s)
        auroc_tf.append(a_t)
        tier_names.append(tname)
        tier_metrics[tname.replace("\n", " ")] = {"stylometric_auroc": round(a_s, 4), "tfidf_auroc": round(a_t, 4)}
    metrics["tier_separability_auroc"] = tier_metrics

    xt = np.arange(len(tier_names))
    b1 = ax2.bar(xt - 0.19, auroc_stylo, 0.36, label="Stylometric LR (6 features)", color="#0F766E")
    b2 = ax2.bar(xt + 0.19, auroc_tf, 0.36, label="TF-IDF (word 1–2) LR", color="#1D4ED8")
    for b, v in zip(b1, auroc_stylo):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=7.8)
    for b, v in zip(b2, auroc_tf):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=7.8)
    ax2.axhline(0.5, color="#DC2626", linestyle=":", linewidth=1.2, label="Random (0.50)")
    ax2.set_xticks(xt, tier_names, fontsize=8.4)
    ax2.set_ylim(0.45, 1.08)
    ax2.set_ylabel("Unseen Test AUROC (fit strictly on Train)")
    ax2.set_title("(b) Tier-Wise Separability: Lexical Signal Drops on Paraphrase", fontweight="bold", pad=10)
    ax2.grid(axis="y", alpha=0.25, linestyle="--")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False, fontsize=8.1)

    fig.savefig(OUT_DIR / "eda_3_stylometric_and_tier_separability.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # EDA 4: Cross-LLM paired shift geometry (topic-free!) & pair cosine
    # ------------------------------------------------------------------
    svd = TruncatedSVD(n_components=48, random_state=42).fit(X_tf_train)
    Z_train = svd.transform(X_tf_train)
    Z_test = svd.transform(X_tf_test)

    # Subtract each passage's own source Human vector (paired Δz = z_AI - z_H)
    # so Train-vs-Test thesis-topic difference CANNOT create fake separation!
    h_idx_tr = {r["passage_id"]: i for i, r in enumerate(train) if not r["label"]}
    h_idx_te = {r["passage_id"]: i for i, r in enumerate(test) if not r["label"]}
    llm_shifts_paired = {}
    llm_split = {}
    for split_tag, rows, Z, hmap in (
        ("seen", train, Z_train, h_idx_tr),
        ("unseen", test, Z_test, h_idx_te),
    ):
        for g in sorted({r["model_name"] for r in rows if r["label"]}):
            diffs = [
                Z[i] - Z[hmap[r["source_passage_id"]]]
                for i, r in enumerate(rows)
                if r["label"] and r["model_name"] == g and r.get("source_passage_id") in hmap
            ]
            llm_shifts_paired[g] = np.mean(diffs, axis=0)
            llm_split[g] = split_tag

    shift_names = sorted(llm_shifts_paired)
    shifts = np.vstack([llm_shifts_paired[g] for g in shift_names])
    shift_norm = shifts / np.maximum(np.linalg.norm(shifts, axis=1, keepdims=True), 1e-12)
    cos_mat = shift_norm @ shift_norm.T
    tri = cos_mat[np.triu_indices(len(shift_names), k=1)]
    metrics["cross_llm_shift_cosine"] = {
        "method": "paired_delta_z_minus_source_human",
        "mean": round(float(tri.mean()), 4),
        "min": round(float(tri.min()), 4),
        "max": round(float(tri.max()), 4),
        "seen_to_unseen_mean": round(
            float(
                np.mean(
                    [
                        cos_mat[i, j]
                        for i, gi in enumerate(shift_names)
                        for j, gj in enumerate(shift_names)
                        if llm_split[gi] == "seen" and llm_split[gj] == "unseen"
                    ]
                )
            ),
            4,
        ),
    }

    origin = np.zeros((1, shifts.shape[1]))
    pca = PCA(n_components=2, random_state=42).fit(np.vstack([origin, shifts]))
    coords = pca.transform(np.vstack([origin, shifts]))
    hx, hy = coords[0]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.8), layout="constrained")
    ax1.scatter([hx], [hy], s=150, marker="*", color="#0F172A", zorder=5, label="Origin (Δz = 0, Human)")
    ax1.annotate("Origin\n(Human)", (hx, hy), xytext=(-8, -22), textcoords="offset points", ha="center", fontsize=7.6, fontweight="bold", color="#0F172A")
    seen_done, unseen_done = False, False
    pts_for_label = []
    for idx_g, g in enumerate(shift_names, start=1):
        px, py = coords[idx_g]
        is_seen = llm_split[g] == "seen"
        col = "#0F766E" if is_seen else "#B45309"
        lbl = "5 Seen LLMs" if (is_seen and not seen_done) else ("9 Unseen LLMs" if (not is_seen and not unseen_done) else None)
        if is_seen:
            seen_done = True
        else:
            unseen_done = True
        ax1.plot([hx, px], [hy, py], color=col, alpha=0.35, linewidth=1.1, zorder=1)
        ax1.scatter([px], [py], s=72, color=col, edgecolor="white", linewidth=0.7, zorder=4, label=lbl)
        sname = (
            short_llm(g)
            .replace("-Instruct", "")
            .replace("-2603", "")
            .replace("-550B-A55B", "")
            .replace("NVIDIA-", "")
        )
        pts_for_label.append((px, py, sname, col))

    # Spread text annotations vertically with simple greedy repulsion to prevent any overlap
    pts_for_label.sort(key=lambda t: t[1])
    span_y = max(max(p[1] for p in pts_for_label) - min(p[1] for p in pts_for_label), 1e-4)
    min_dy = span_y * 0.085
    placed_y = []
    for px, py, sname, col in pts_for_label:
        ty = py
        for prev_x, prev_y in placed_y:
            if abs(px - prev_x) < 0.025 and abs(ty - prev_y) < min_dy:
                ty = prev_y + min_dy
        placed_y.append((px, ty))
        if "Nemotron" in sname:
            tx, ty, ha = px - 0.001, py - 0.0042, "center"
        else:
            tx, ty, ha = px + 0.0022, ty, "left"
        ax1.annotate(
            sname,
            xy=(px, py),
            xytext=(tx, ty),
            fontsize=6.9,
            color=col,
            va="center",
            ha=ha,
            arrowprops={"arrowstyle": "-", "color": col, "alpha": 0.35, "lw": 0.6}
            if (abs(ty - py) > span_y * 0.02 or "Nemotron" in sname)
            else None,
        )
    ax1.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)")
    ax1.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)")
    ax1.set_title(
        f"(a) Topic-Free Paired Shifts Δz = z_AI − z_H (Seen→Unseen cos = {metrics['cross_llm_shift_cosine']['seen_to_unseen_mean']:.2f})",
        fontweight="bold",
        pad=10,
    )
    ax1.grid(alpha=0.25, linestyle="--")
    ax1.margins(x=0.28, y=0.20)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, frameon=False, fontsize=8.2)

    # Right: TF-IDF cosine similarity proving topic dominance over style
    rng = np.random.default_rng(42)
    h_idx_map = {r["passage_id"]: i for i, r in enumerate(train) if not r["label"]}
    pair_list = [
        (h_idx_map[r["source_passage_id"]], i)
        for i, r in enumerate(train)
        if r["label"] and r.get("source_passage_id") in h_idx_map
    ]
    sel_pairs = rng.choice(len(pair_list), size=min(3000, len(pair_list)), replace=False)
    cos_same = np.array(
        [
            float(X_tf_train[pair_list[k][0]].multiply(X_tf_train[pair_list[k][1]]).sum())
            for k in sel_pairs
        ]
    )
    h_indices = [i for i, r in enumerate(train) if not r["label"]]
    a_indices = [i for i, r in enumerate(train) if r["label"]]
    h_docs = [train[i]["document_id"] for i in h_indices]
    a_docs = [train[i]["document_id"] for i in a_indices]

    def sample_diff_doc_cos(indices, docs, n=3000):
        vals = []
        while len(vals) < n:
            i, j = rng.integers(0, len(indices), size=2)
            if docs[i] != docs[j]:
                vals.append(float(X_tf_train[indices[i]].multiply(X_tf_train[indices[j]]).sum()))
        return np.array(vals)

    cos_hh = sample_diff_doc_cos(h_indices, h_docs)
    cos_aa = sample_diff_doc_cos(a_indices, a_docs)
    metrics["tfidf_cosine_similarity"] = {
        "same_passage_H_AI": {"mean": round(float(cos_same.mean()), 4), "median": round(float(np.median(cos_same)), 4)},
        "diff_doc_H_H": {"mean": round(float(cos_hh.mean()), 4), "median": round(float(np.median(cos_hh)), 4)},
        "diff_doc_AI_AI": {"mean": round(float(cos_aa.mean()), 4), "median": round(float(np.median(cos_aa)), 4)},
    }

    bins_c = np.linspace(0, 0.9, 36)
    for vals, lbl, col in (
        (cos_hh, f"Human–Human diff. thesis (med={np.median(cos_hh):.2f})", "#475569"),
        (cos_aa, f"AI–AI diff. thesis (med={np.median(cos_aa):.2f})", "#D97706"),
        (cos_same, f"Human–AI SAME passage (med={np.median(cos_same):.2f})", "#1D4ED8"),
    ):
        ax2.hist(vals, bins=bins_c, density=True, alpha=0.45, color=col, edgecolor=col, linewidth=0.7, label=lbl)
        ax2.axvline(np.median(vals), color=col, linestyle="--", linewidth=1.3)
    ax2.set_xlabel("TF-IDF Cosine Similarity (Train)")
    ax2.set_ylabel("Density")
    ax2.set_xlim(0, 0.9)
    ax2.set_title("(b) Topic Similarity Dominates Style → Why Paired Contrast Helps", fontweight="bold", pad=10)
    ax2.grid(axis="y", alpha=0.25, linestyle="--")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=1, frameon=False, fontsize=8.0)

    fig.savefig(OUT_DIR / "eda_4_cross_llm_geometry_and_pairs.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    (OUT_DIR / "eda_metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print("EDA_COMPLETE", json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
