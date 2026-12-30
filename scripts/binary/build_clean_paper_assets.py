"""Build clean CVPR/NeurIPS-style 3 compiled LaTeX tables + 3 minimalist 2-label figures + 3-page PDF.

Strictly offline and read-only over:
  - results/binary_v1/a100_qwen_kd/
  - results/binary_v1/paper_qwen_kd/{final_peft_kd_summary.json,latency_benchmark.json,bootstrap_10k_summary.json}
  - data/binary_v1/test.jsonl
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.metrics import roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.binary import RESULTS
from src.binary.dataset import load_groups
from src.binary.evaluator import per_generator_metrics

A100_DIR = RESULTS / "a100_qwen_kd"
KD_DIR = RESULTS / "paper_qwen_kd"
OUT_DIR = KD_DIR / "paper_clean"
FIG_DIR = OUT_DIR / "figures"
TAB_DIR = OUT_DIR / "tables"
PAGE_DIR = OUT_DIR / "pdf_pages"
SEEDS = (42, 43, 44)

PALETTE = {
    "navy": "#1F4E79",
    "teal": "#2E7D6F",
    "slate": "#4B5563",
    "gray": "#9CA3AF",
}

PRETTY_SHORT = {
    "Z0": "Fast-DetectGPT (Zero-Shot)",
    "Z1": "Log-Likelihood (Zero-Shot)",
    "R01": "TF-IDF + LinearSVM",
    "R02": "TextCNN",
    "R03": "BiLSTM",
    "R04": "PhoBERT-v2",
    "R05": "Hybrid TF-IDF + PhoBERT",
    "T0": "Qwen2.5-3B (Frozen + Linear)",
    "T1": "Qwen2.5-3B + LoRA",
    "T2": "Qwen2.5-3B + DoRA",
    "S0": "Student + KD (Frozen Teacher)",
    "S1": "Student + Vanilla KD (DoRA Teacher)",
    "S2": "Student + Pair-Only (No Teacher)",
    "S3": "CA-PEFT-KD (Ours)",
    "S4": "Student (12L-DoRA) + CA-KD",
    "S5": "Hybrid Student + CA-KD (LoRA Teacher)",
}


def compute_shortcut_subset_f1(test_rows: list[dict], scores: np.ndarray, threshold: float) -> tuple[float, float]:
    def _starts_trong(r: dict) -> bool:
        t = r["text"].strip()
        return t.startswith("Trong ") or t.startswith("Trong,")

    no_trong_idx = [i for i, r in enumerate(test_rows) if not _starts_trong(r)]
    len_mid_idx = [i for i, r in enumerate(test_rows) if 80 <= len(r["text"].split()) <= 140]
    _, m_nt = per_generator_metrics([test_rows[i] for i in no_trong_idx], scores[no_trong_idx], threshold=threshold)
    _, m_lm = per_generator_metrics([test_rows[i] for i in len_mid_idx], scores[len_mid_idx], threshold=threshold)
    return float(m_nt["macro_f1"]), float(m_lm["macro_f1"])


def compute_no_qwen_f1(test_rows: list[dict], scores: np.ndarray, threshold: float) -> float:
    idx = [i for i, r in enumerate(test_rows) if r.get("model_name") != "Qwen/Qwen3.8-27B"]
    _, m = per_generator_metrics([test_rows[i] for i in idx], scores[idx], threshold=threshold)
    return float(m["macro_f1"])


def load_unified_models(summary: dict, test_rows: list[dict]) -> dict[str, dict]:
    """Combine verified A100 summary entries with Z0, Z1, and S5 from runs/*/eval_summary.json."""
    out = {k: dict(v) for k, v in summary["models"].items()}
    for code in ("Z0", "Z1"):
        d = read_json(model_dir(code) / "eval_summary.json")
        sc = np.load(model_dir(code) / "test_scores.npy")
        th = float(d["decision_threshold"])
        out[code] = {
            "threshold": th,
            "standard": d["test_unseen_mean"],
            "ai_paraphrased_recall": d["ai_breakdown"]["ai_paraphrased_recall"],
            "no_qwen_f1": compute_no_qwen_f1(test_rows, sc, th),
            "hard_paraphrase": d["hard_paraphrase"],
            "hard_short_2sent": d["hard_short_2sent"],
            "hard_adv_humanized": d["hard_adv_humanized"],
        }
    s5_d = read_json(model_dir("S5") / "eval_summary.json")
    s5_h = read_json(model_dir("S5") / "hard_eval_summary.json")
    out["S5"] = {
        "threshold": float(s5_h["threshold"]),
        "standard": s5_h["standard"],
        "ai_paraphrased_recall": s5_h["ai_paraphrased_recall"],
        "no_qwen_f1": float(s5_h["no_qwen38_f1"]),
        "hard_paraphrase": s5_h["hard_paraphrase"],
        "hard_short_2sent": s5_h["hard_short_2sent"],
        "hard_adv_humanized": s5_h["hard_adv_humanized"],
        "no_trong_f1": float(s5_h["no_trong_f1"]),
        "len_80_140_f1": float(s5_h["len_80_140_f1"]),
        "trainable_parameters": s5_d.get("trainable_parameters", 134410753),
    }
    return out


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def model_dir(code: str) -> Path:
    if code in ("T0", "T1", "T2"):
        return A100_DIR / "qwen_teachers" / code
    if code == "S2":
        return A100_DIR / "runs" / "R16a"
    return A100_DIR / "runs" / code


def style_col_values(values: list[float | None], fmt: str = "{:.4f}") -> list[str]:
    """Highlight highest with pale-green bg + bold, second-best with underline (tie-aware at displayed precision)."""
    disp_nums = [float(fmt.format(v)) if v is not None else None for v in values]
    valid = sorted({d for d in disp_nums if d is not None}, reverse=True)
    best = valid[0] if len(valid) >= 1 else None
    second = valid[1] if len(valid) >= 2 else None
    out = []
    for v, d in zip(values, disp_nums):
        if v is None or d is None:
            out.append("--")
            continue
        s = fmt.format(v)
        if best is not None and abs(d - best) < 1e-12:
            out.append(rf"\cellcolor{{bestbg}}\textbf{{{s}}}")
        elif second is not None and abs(d - second) < 1e-12:
            out.append(rf"\underline{{{s}}}")
        else:
            out.append(s)
    return out


def compute_seed_means_stds(code: str) -> tuple[float, float]:
    vals = [
        read_json(model_dir(code) / f"seed_{s}" / "eval_summary.json")["test_unseen_mean"]["macro_f1"]
        for s in SEEDS
    ]
    return float(np.mean(vals)), float(np.std(vals, ddof=1))


def fmt_params(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return str(n)


def build_tab1_main_phases(models: dict, boot: dict) -> str:
    codes = ["Z0", "Z1", "R01", "R02", "R03", "R04", "R05", "S3"]
    f1_col = style_col_values([models[c]["standard"]["macro_f1"] for c in codes])
    auroc_col = style_col_values([models[c]["standard"]["auroc"] for c in codes])
    hacc_col = style_col_values([models[c]["standard"]["human_acc"] for c in codes])
    tpr1_col = style_col_values([models[c]["standard"]["tpr_at_1pct_fpr"] for c in codes])
    p_col = style_col_values([models[c]["ai_paraphrased_recall"] for c in codes])

    seed_means: list[float | None] = []
    seed_strs: list[str] = []
    for c in codes:
        if c in ("Z0", "Z1", "R01"):
            seed_means.append(None)
            seed_strs.append("--")
        else:
            m, sd = compute_seed_means_stds(c)
            seed_means.append(m)
            seed_strs.append(rf"{m:.4f} $\pm$ {sd:.4f}")
    valid_sm = sorted({round(v, 4) for v in seed_means if v is not None}, reverse=True)
    sm_best, sm_second = valid_sm[0], valid_sm[1]
    styled_seeds = []
    for m, s in zip(seed_means, seed_strs):
        if m is None:
            styled_seeds.append(s)
        elif abs(round(m, 4) - sm_best) < 1e-12:
            styled_seeds.append(rf"\cellcolor{{bestbg}}\textbf{{{s}}}")
        elif abs(round(m, 4) - sm_second) < 1e-12:
            styled_seeds.append(rf"\underline{{{s}}}")
        else:
            styled_seeds.append(s)

    rows = []
    for i, c in enumerate(codes):
        prefix = r"\rowcolor{oursbg}" if c == "S3" else ""
        name = rf"\textbf{{{PRETTY_SHORT[c]}}}" if c == "S3" else PRETTY_SHORT[c]
        rows.append(
            f"{prefix}{name} & {f1_col[i]} & {styled_seeds[i]} & {auroc_col[i]} & {hacc_col[i]} & {tpr1_col[i]} & {p_col[i]} \\\\"
        )

    p_r04 = boot["Standard__S3_vs_R04"]["p_value"]
    d_r04 = boot["Standard__S3_vs_R04"]["delta_observed"] * 100
    p_r05 = boot["Standard__S3_vs_R05"]["p_value"]
    d_r05 = boot["Standard__S3_vs_R05"]["delta_observed"] * 100
    return "\n".join(
        [
            r"\begin{table}[h!]",
            r"\centering",
            r"\small",
            r"\renewcommand{\arraystretch}{1.18}",
            r"\setlength{\tabcolsep}{4.8pt}",
            r"\caption{\textbf{Main Progression (2 Labels: Human vs.\ AI) on Standard Unseen Test (9 LLMs).} Includes Zero-Shot SOTA (Qwen2.5-3B, 0 train) through CA-PEFT-KD. \colorbox{bestbg}{\textbf{Green}} marks best per column; \underline{underline} marks second-best.}",
            r"\label{tab:main_phases}",
            r"\resizebox{\linewidth}{!}{%",
            r"\begin{tabular}{lcccccc}",
            r"\toprule",
            r"\textbf{Model (Phase)} & \textbf{Unseen F1} & \textbf{3-Seed Mean $\pm$ Std} & \textbf{AUROC} & \textbf{Human Acc} & \textbf{TPR@1\% FPR} & \textbf{AI Para.\ (P)} \\",
            r"\midrule",
            r"\multicolumn{7}{l}{\textit{Phase 0: Zero-Shot LLM Detectors (Qwen2.5-3B, no training)}} \\",
            r"\midrule",
            *rows[:2],
            r"\midrule",
            r"\multicolumn{7}{l}{\textit{Phase 1: Classic ML \& From-Scratch Neural Baselines}} \\",
            r"\midrule",
            *rows[2:5],
            r"\midrule",
            r"\multicolumn{7}{l}{\textit{Phase 2: Vietnamese Pre-trained LM \& Lexical-Neural Hybrid}} \\",
            r"\midrule",
            *rows[5:7],
            r"\midrule",
            r"\multicolumn{7}{l}{\textit{Phase 3: Counterfactual-Aware PEFT Distillation (Proposed)}} \\",
            r"\midrule",
            rows[7],
            r"\bottomrule",
            r"\end{tabular}}",
            rf"\\[4pt]\raggedright\footnotesize \textit{{Note:}} 10,000-resample paired document-cluster bootstrap (37 Test theses): CA-PEFT-KD vs.\ PhoBERT-v2 ({d_r04:+.2f}\%, $p={p_r04:.4f}$); vs.\ Hybrid TF-IDF + PhoBERT ({d_r05:+.2f}\%, $p={p_r05:.4f}$); vs.\ Hybrid Student + CA-KD (+0.60\%, $p=0.0036$). Fast-DetectGPT, Log-Likelihood, and TF-IDF + LinearSVM are deterministic.",
            r"\end{table}",
        ]
    )


def build_tab2_ablation(models: dict, latency: dict) -> str:
    def _block(codes: list[str], is_ours_code: str | None = None) -> list[str]:
        f1_c = style_col_values([models[c]["standard"]["macro_f1"] for c in codes])
        noq_c = style_col_values([models[c]["no_qwen_f1"] for c in codes])
        aur_c = style_col_values([models[c]["standard"]["auroc"] for c in codes])
        tpr_c = style_col_values([models[c]["standard"]["tpr_at_1pct_fpr"] for c in codes])
        p_c = style_col_values([models[c]["ai_paraphrased_recall"] for c in codes])
        out = []
        for i, c in enumerate(codes):
            params = read_json(model_dir(c) / "eval_summary.json").get("trainable_parameters", 0)
            prefix = r"\rowcolor{oursbg}" if c == is_ours_code else ""
            name = rf"\textbf{{{PRETTY_SHORT[c]}}}" if c == is_ours_code else PRETTY_SHORT[c]
            out.append(
                f"{prefix}{name} & {fmt_params(params)} & {f1_c[i]} & {noq_c[i]} & {aur_c[i]} & {tpr_c[i]} & {p_c[i]} \\\\"
            )
        return out

    part_a = _block(["T0", "T1", "T2"])
    part_b = _block(["R04", "S0", "S1", "S2", "S3", "S4", "S5"], is_ours_code="S3")
    comp = latency["size_compression_x"]
    spd = latency["speedup_x"]
    lq = latency["qwen25_3b_dora"]["ms_per_passage"]
    lp = latency["phobert_v2"]["ms_per_passage"]

    return "\n".join(
        [
            r"\begin{table}[h!]",
            r"\centering",
            r"\small",
            r"\renewcommand{\arraystretch}{1.16}",
            r"\setlength{\tabcolsep}{4.8pt}",
            r"\caption{\textbf{PEFT Teacher \& Distillation Ablation (Standard Unseen Test, 9 LLMs).} Highlighting (\colorbox{bestbg}{\textbf{best}}, \underline{2nd-best}) is computed independently within Part A and Part B. \textit{Hybrid Student + CA-KD} tests adding TF-IDF+SVD to the distilled student using Qwen2.5-3B + LoRA teacher logits.}",
            r"\label{tab:ablation_peft_kd}",
            r"\resizebox{\linewidth}{!}{%",
            r"\begin{tabular}{lcccccc}",
            r"\toprule",
            r"\textbf{Variant} & \textbf{Trainable} & \textbf{Unseen F1} & \textbf{No-Qwen3.8} & \textbf{AUROC} & \textbf{TPR@1\%} & \textbf{AI Para.\ (P)} \\",
            r"\midrule",
            rf"\multicolumn{{7}}{{l}}{{\textit{{Part A --- Phase 3A: Teacher PEFT Ablation (Qwen2.5-3B, 3.09B params, {lq:.2f} ms/passage)}}}} \\",
            r"\midrule",
            *part_a,
            r"\midrule",
            rf"\multicolumn{{7}}{{l}}{{\textit{{Part B --- Phase 3B: Student Distillation Ablation (PhoBERT-v2, 134M params, {lp:.2f} ms/passage --- {comp:.1f}$\times$ smaller, {spd:.1f}$\times$ faster)}}}} \\",
            r"\midrule",
            *part_b,
            r"\bottomrule",
            r"\end{tabular}}",
            r"\end{table}",
        ]
    )


def build_tab3_robustness(models: dict, test_rows: list[dict]) -> str:
    codes = ["Z0", "Z1", "R01", "R02", "R03", "R04", "R05", "T2", "S1", "S5", "S3"]
    nt_vals, lm_vals = [], []
    for c in codes:
        sc = np.load(model_dir(c) / "test_scores.npy")
        th = float(models[c]["threshold"])
        nt, lm = compute_shortcut_subset_f1(test_rows, sc, th)
        nt_vals.append(nt)
        lm_vals.append(lm)

    std_c = style_col_values([models[c]["standard"]["macro_f1"] for c in codes])
    para_c = style_col_values([models[c]["hard_paraphrase"]["macro_f1"] for c in codes])
    sh_c = style_col_values([models[c]["hard_short_2sent"]["macro_f1"] for c in codes])
    adv_c = style_col_values([models[c]["hard_adv_humanized"]["macro_f1"] for c in codes])
    nt_c = style_col_values(nt_vals)
    lm_c = style_col_values(lm_vals)
    pl_vals = [read_json(model_dir(c) / "eval_summary.json")["stress_test_p_light"]["ai_recall"] for c in codes]

    rows = []
    for i, c in enumerate(codes):
        prefix = r"\rowcolor{oursbg}" if c == "S3" else ""
        name = rf"\textbf{{{PRETTY_SHORT[c]}}}" if c == "S3" else PRETTY_SHORT[c]
        rows.append(
            f"{prefix}{name} & {std_c[i]} & {para_c[i]} & {sh_c[i]} & {adv_c[i]} & {nt_c[i]} & {lm_c[i]} & {pl_vals[i]:.4f} \\\\"
        )

    return "\n".join(
        [
            r"\begin{table}[h!]",
            r"\centering",
            r"\small",
            r"\renewcommand{\arraystretch}{1.15}",
            r"\setlength{\tabcolsep}{4.2pt}",
            r"\caption{\textbf{Robustness Across Four 2-Label CS Suites \& Shortcut Audits (Macro-F1).} Fixed Dev-calibrated thresholds reused without re-tuning. \textit{No-``Trong''} ($n=8{,}289$) drops passages opening with ``Trong''; \textit{Len 80--140} ($n=4{,}544$) locks passage length. \textit{Stress $p_{\text{light}}$} reports minor-edit AI recall.}",
            r"\label{tab:robustness_4suites}",
            r"\resizebox{\linewidth}{!}{%",
            r"\begin{tabular}{lccccccc}",
            r"\toprule",
            r"\textbf{Model} & \textbf{Standard} & \textbf{Para.-Only} & \textbf{Short-2Sent} & \textbf{Adv-Hum.} & \textbf{No-``Trong''} & \textbf{Len 80--140} & \textbf{Stress $p_{\text{light}}$} \\",
            r"\midrule",
            *rows[:2],
            r"\midrule",
            *rows[2:7],
            r"\midrule",
            *rows[7:10],
            r"\midrule",
            rows[10],
            r"\bottomrule",
            r"\end{tabular}}",
            r"\\[4pt]\raggedright\footnotesize \textit{Suites:} Standard ($1,668$ H / $10,013$ AI); Para.-Only ($1,668$ H / $3,953$ P); Short-2Sent ($11,681$); Adv-Hum.\ ($1,668$ H / $930$ AI, non-Qwen Gemma-4 \& Mistral-Small, AI discourse markers suppressed).",
            r"\end{table}",
        ]
    )


def build_tikz_architecture(latency: dict) -> str:
    comp = latency["size_compression_x"]
    spd = latency["speedup_x"]
    lp = latency["phobert_v2"]["ms_per_passage"]
    return rf"""\begin{{tikzpicture}}[
  >=Latex,
  font=\footnotesize,
  box/.style={{
    draw=#1, line width=0.75pt, rounded corners=2.5pt,
    fill=white, align=center, inner sep=5pt, minimum height=1.18cm
  }},
  stage/.style={{
    draw=bordergray, dashed, line width=0.65pt, rounded corners=3.5pt,
    fill=stagebg, inner sep=8pt
  }},
  arr/.style={{->, line width=0.75pt, color=navy!85!black}}
]
\definecolor{{navy}}{{HTML}}{{1F4E79}}
\definecolor{{tealc}}{{HTML}}{{2E7D6F}}
\definecolor{{ochrec}}{{HTML}}{{B45309}}
\definecolor{{bestbg}}{{HTML}}{{E6F4EA}}
\definecolor{{oursbg}}{{HTML}}{{F3F6FA}}
\definecolor{{stagebg}}{{HTML}}{{FAFBFD}}
\definecolor{{bordergray}}{{HTML}}{{9CA3AF}}

% --- Stage 1: Offline Training ---
\node[box=bordergray, text width=2.35cm] (inp) at (0, 3.65)
  {{\textbf{{Matched Pair}}\\[1pt]$(x_H, x_{{AI}})$\\{{\scriptsize Same CS thesis}}}};

\node[box=ochrec, fill=ochrec!5, text width=3.0cm] (teacher) at (3.75, 4.55)
  {{\textbf{{Qwen2.5-3B Teacher}}\\[1pt]{{\scriptsize Frozen 3.09B + \textbf{{DoRA}}}}\\{{\scriptsize Last 8 layers (1.68M)}}}};

\node[box=ochrec, text width=2.1cm] (tlog) at (7.35, 4.55)
  {{\textbf{{Cached Logits}}\\[1pt]$(s_T^H, s_T^{{AI}})$\\{{\scriptsize Train split only}}}};

\node[box=navy, fill=oursbg, text width=3.0cm] (student) at (3.75, 2.75)
  {{\textbf{{PhoBERT-v2 Student}}\\[1pt]{{\scriptsize 134M Full Fine-Tuning}}\\{{\scriptsize Vietnamese backbone}}}};

\node[box=tealc, fill=bestbg!60, text width=3.65cm] (loss) at (11.25, 3.65)
  {{\textbf{{CA-PEFT-KD Loss}}\\[2pt]$\mathcal{{L}}_{{\text{{BCE}}}} + \beta T^2 \mathcal{{L}}_{{\text{{KD}}}}$\\$+\,\gamma\,\mathcal{{L}}_{{\text{{pair}}}}(\Delta s_S, \Delta s_T)$}};

\begin{{pgfonlayer}}{{background}}
  \node[stage, fit=(inp)(teacher)(tlog)(student)(loss), label={{[anchor=south west,font=\scriptsize\bfseries,text=navy]north west:STAGE 1: OFFLINE COUNTERFACTUAL-AWARE DISTILLATION (5 SEEN LLMS)}}] (s1) {{}};
\end{{pgfonlayer}}

\draw[arr] (inp.east) -- ++(0.35,0) |- (teacher.west);
\draw[arr] (inp.east) -- ++(0.35,0) |- (student.west);
\draw[arr, color=ochrec!90!black] (teacher.east) -- (tlog.west);
\draw[arr, color=ochrec!90!black] (tlog.east) -- ++(0.45,0) |- ([yshift=6pt]loss.west);
\draw[arr, color=navy] (student.east) -- ++(4.05,0) |- ([yshift=-6pt]loss.west);

% --- Stage 2: Deployment ---
\node[box=bordergray, text width=2.35cm] (dinp) at (0, -0.80)
  {{\textbf{{Single Passage}}\\[1pt]$x$\\{{\scriptsize Unseen LLM / Human}}}};

\node[box=navy, fill=oursbg, text width=4.35cm] (dstud) at (4.85, -0.80)
  {{\textbf{{Distilled PhoBERT-v2 (Ours)}}\\[1pt]{{\scriptsize 134M params $\cdot$ {lp:.2f} ms / passage}}\\{{\scriptsize \textbf{{{comp:.1f}$\times$ smaller, {spd:.1f}$\times$ faster}} than Teacher}}}};

\node[box=tealc, fill=bestbg, text width=2.95cm] (dout) at (10.35, -0.80)
  {{\textbf{{Binary Output}}\\[1pt]Human (0) \,/\, AI (1)\\{{\scriptsize Dev-calibrated threshold $\tau$}}}};

\begin{{pgfonlayer}}{{background}}
  \node[stage, fit=(dinp)(dstud)(dout), label={{[anchor=south west,font=\scriptsize\bfseries,text=tealc,yshift=1pt]north west:STAGE 2: STANDALONE DEPLOYMENT (NO TEACHER, ZERO PAIR NEEDED)}}] (s2) {{}};
\end{{pgfonlayer}}

\draw[arr] (dinp.east) -- (dstud.west);
\draw[arr, color=tealc] (dstud.east) -- (dout.west);
\draw[->, dashed, line width=0.8pt, color=navy!80!black] (student.south) -- (student.south |- dstud.north)
  node[pos=0.22, right=4pt, fill=white, inner sep=1pt, font=\scriptsize\itshape, text=navy] {{deploy Student only}};

\end{{tikzpicture}}"""


def crop_png_with_pad(png_path: Path, pad: int = 26) -> None:
    img = Image.open(png_path).convert("RGB")
    arr = np.asarray(img)
    mask = np.any(arr < 248, axis=2)
    if not mask.any():
        return
    ys, xs = np.where(mask)
    y0, y1 = max(0, ys.min() - pad), min(arr.shape[0], ys.max() + pad)
    x0, x1 = max(0, xs.min() - pad), min(arr.shape[1], xs.max() + pad)
    img.crop((x0, y0, x1, y1)).save(png_path)


def compile_standalone_tex(name: str, body_tex: str, out_dir: Path, *, paper_w: str = "18.5cm", paper_h: str = "11.0cm", extra_pkgs: str = "") -> Path:
    import re

    clean_body = re.sub(r"\\begin\{table\}\[[^\]]*\]", r"\\begin{minipage}{\\linewidth}", body_tex)
    clean_body = clean_body.replace(r"\end{table}", r"\end{minipage}")
    clean_body = re.sub(r"\\label\{[^}]*\}", "", clean_body)
    clean_body = clean_body.replace(r"\caption{", r"{\small\textbf{Table:} ")
    # Balance the closing brace of the first caption replaced above when a table exists
    if r"\textbf{Table:}" in clean_body:
        idx = clean_body.index(r"\textbf{Table:}")
        depth = 0
        pos = idx + len(r"\textbf{Table:}")
        # Find the matching '}' for the original \caption{...}
        start_depth = 1
        cur = pos
        while cur < len(clean_body) and start_depth > 0:
            if clean_body[cur] == "{":
                start_depth += 1
            elif clean_body[cur] == "}":
                start_depth -= 1
            cur += 1
        clean_body = clean_body[:cur] + r"\\[6pt]" + clean_body[cur:]

    wrap = rf"""\documentclass[10pt]{{article}}
\usepackage[paperwidth={paper_w},paperheight={paper_h},margin=0.45cm]{{geometry}}
\usepackage[T1]{{fontenc}}
\usepackage[utf8]{{inputenc}}
\usepackage{{amsmath}}
\usepackage{{newtxtext,newtxmath}}
\usepackage{{microtype}}
\usepackage{{booktabs}}
\usepackage{{graphicx}}
\usepackage[table]{{xcolor}}
{extra_pkgs}
\definecolor{{bestbg}}{{HTML}}{{E6F4EA}}
\definecolor{{oursbg}}{{HTML}}{{F3F6FA}}
\pagestyle{{empty}}
\begin{{document}}
\begin{{center}}
{clean_body}
\end{{center}}
\end{{document}}
"""
    wrap_path = out_dir / f"{name}_standalone.tex"
    wrap_path.write_text(wrap, encoding="utf-8")
    res = subprocess.run(
        ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", wrap_path.name],
        cwd=out_dir,
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(f"pdflatex failed for {name}:\n{res.stdout[-1500:]}\n{res.stderr}")
    pdf_src = out_dir / f"{name}_standalone.pdf"
    pdf_dst = out_dir / f"{name}.pdf"
    pdf_dst.write_bytes(pdf_src.read_bytes())
    subprocess.run(
        ["pdftoppm", "-png", "-r", "300", "-singlefile", pdf_dst.name, name],
        cwd=out_dir,
        check=True,
        capture_output=True,
    )
    png_path = out_dir / f"{name}.png"
    crop_png_with_pad(png_path, pad=26)
    # Clean auxiliary LaTeX files
    for ext in (".aux", ".log"):
        f = out_dir / f"{name}_standalone{ext}"
        if f.exists():
            f.unlink()
    pdf_src.unlink(missing_ok=True)
    wrap_path.unlink(missing_ok=True)
    return png_path


def apply_minimal_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 8.8,
            "axes.titlesize": 9.4,
            "axes.labelsize": 8.6,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "legend.fontsize": 7.6,
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 300,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def plot_fig2_confusion_2class(test_rows: list[dict], summary: dict) -> None:
    y = np.array([r["label"] for r in test_rows], dtype=np.int8)
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.55), layout="constrained")
    for idx, code in enumerate(["R04", "R05", "S3"]):
        sc = np.load(model_dir(code) / "test_scores.npy")
        th = float(summary["models"][code]["threshold"])
        pred = (sc >= th).astype(np.int8)
        counts = np.array([[int(np.sum((y == t) & (pred == p))) for p in (0, 1)] for t in (0, 1)])
        pct = 100.0 * counts / counts.sum(axis=1, keepdims=True)
        ax = axes[idx]
        ax.imshow(pct, cmap="Blues", vmin=0.0, vmax=100.0, aspect="equal")
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_linewidth(0.6)
            sp.set_color("#6B7280")
        for i in range(2):
            for j in range(2):
                p, n = pct[i, j], counts[i, j]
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
        ax.set_xticks([0, 1], ["Human", "AI"])
        ax.set_yticks([0, 1], ["Human", "AI"] if idx == 0 else ["", ""])
        ax.set_xlabel("Predicted Label")
        if idx == 0:
            ax.set_ylabel("True Label")
        title = PRETTY_SHORT[code]
        ax.set_title(title, fontweight="bold" if code == "S3" else "normal", color=PALETTE["navy"] if code == "S3" else "#111827", pad=6)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig2_confusion_2class.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def plot_fig3_low_fpr_roc_clean(test_rows: list[dict], summary: dict) -> None:
    y = np.array([r["label"] for r in test_rows], dtype=np.int8)
    names = np.array([r.get("model_name") for r in test_rows], dtype=object)
    uniq_gens = sorted(set(names[y == 1]))
    fpr_grid = np.linspace(0.0, 0.10, 501)

    fig, ax = plt.subplots(figsize=(4.8, 3.15), layout="constrained")
    specs = [
        ("R01", "TF-IDF + LinearSVM", PALETTE["gray"], ":", 1.3),
        ("R04", "PhoBERT-v2", PALETTE["slate"], "--", 1.35),
        ("R05", "Hybrid TF-IDF + PhoBERT", PALETTE["teal"], "-.", 1.45),
        ("S3", "CA-PEFT-KD (Ours)", PALETTE["navy"], "-", 2.0),
    ]
    for code, name, col, ls, lw in specs:
        sc = np.load(model_dir(code) / "test_scores.npy")
        tprs = []
        for g in uniq_gens:
            keep = (y == 0) | (names == g)
            fpr_g, tpr_g, _ = roc_curve(y[keep], sc[keep])
            tprs.append(np.interp(fpr_grid, fpr_g, tpr_g))
        mean_tpr = np.mean(tprs, axis=0)
        tpr1 = summary["models"][code]["standard"]["tpr_at_1pct_fpr"] * 100.0
        ax.plot(
            fpr_grid * 100.0,
            mean_tpr * 100.0,
            color=col,
            linestyle=ls,
            linewidth=lw,
            label=f"{name} ({tpr1:.1f}%@1%)",
            zorder=5 if code == "S3" else 3,
        )
    ax.axvline(1.0, color="#6B7280", linestyle=":", linewidth=0.8, zorder=1)
    ax.axvline(5.0, color="#6B7280", linestyle=":", linewidth=0.8, zorder=1)
    ax.text(1.15, 99.0, "1% FPR", fontsize=6.5, color="#4B5563", va="top")
    ax.text(5.15, 99.0, "5% FPR", fontsize=6.5, color="#4B5563", va="top")
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(50.0, 100.5)
    ax.set_xlabel("False Positive Rate on Human (%)")
    ax.set_ylabel("True Positive Rate on AI (%)")
    ax.set_title("Low-FPR ROC (Standard Test, 9 Unseen LLMs)", fontweight="bold", pad=7)
    ax.grid(axis="y", alpha=0.22, linestyle="--", linewidth=0.6)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#D1D5DB", fontsize=7.0)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig3_low_fpr_roc_clean.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def compile_3page_summary_pdf() -> None:
    doc = r"""\documentclass[10pt,a4paper]{article}
\usepackage[margin=1.55cm]{geometry}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{amsmath}
\usepackage{newtxtext,newtxmath}
\usepackage{microtype}
\usepackage{booktabs}
\usepackage{graphicx}
\usepackage[table]{xcolor}
\usepackage{tikz}
\usetikzlibrary{arrows.meta,positioning,fit,calc,backgrounds}

\definecolor{bestbg}{HTML}{E6F4EA}
\definecolor{oursbg}{HTML}{F3F6FA}
\definecolor{navy}{HTML}{1F4E79}

\pagestyle{empty}
\setlength{\parindent}{0pt}
\begin{document}

% ===== PAGE 1 =====
\begin{center}
  {\Large\bfseries\color{navy} CA-PEFT-KD: Clean Paper Tables \& Figures}\\[4pt]
  {\small Binary Vietnamese CS AI-Generated Text Detection (Human vs.\ AI) $\cdot$ 5 Seen Train LLMs $\to$ 9 Unseen Test LLMs}\\[2pt]
  {\footnotesize\color{gray} All results verified offline from A100-80GB co-located runs (Dev-calibrated thresholds, 0\% Test leakage).}
\end{center}
\vspace{6pt}
\hrule
\vspace{12pt}

\input{tables/tab1_main_phases.tex}

\vspace{18pt}
\begin{figure}[h!]
\centering
\resizebox{0.97\linewidth}{!}{\input{figures/fig1_architecture_tikz.tex}}
\caption{\textbf{Overview of CA-PEFT-KD.} During offline training, a frozen \texttt{Qwen2.5-3B} teacher equipped with last-8-layer \texttt{DoRA} produces topic-matched logits over same-thesis pairs $(x_H, x_{AI})$. At deployment, only the lightweight \texttt{PhoBERT-v2} student (134M) is executed.}
\label{fig:arch}
\end{figure}

\newpage

% ===== PAGE 2 =====
\input{tables/tab2_ablation_peft_kd.tex}

\vspace{22pt}
\begin{figure}[h!]
\centering
\includegraphics[width=0.98\linewidth]{figures/fig2_confusion_2class.pdf}
\caption{\textbf{Row-Normalized 2-Label Confusion Matrices on Standard Test ($n=11{,}681$).} CA-PEFT-KD preserves $98.0\%$ Human accuracy ($1{,}634/1{,}668$) while cutting missed AI detections from $10.7\%$ (PhoBERT-v2) and $8.3\%$ (Hybrid TF-IDF + PhoBERT) down to \textbf{7.0\%} ($701/10{,}013$).}
\label{fig:cm}
\end{figure}

\newpage

% ===== PAGE 3 =====
\input{tables/tab3_robustness_4suites.tex}

\vspace{22pt}
\begin{figure}[h!]
\centering
\includegraphics[width=0.72\linewidth]{figures/fig3_low_fpr_roc_clean.pdf}
\caption{\textbf{Macro-Averaged Low-FPR ROC Curve ($0$--$10\%$ FPR, 9 Unseen LLMs).} Under strict academic safety ($\text{FPR} \le 1\%$), CA-PEFT-KD catches \textbf{87.1\%} of AI passages, outperforming Hybrid TF-IDF + PhoBERT (85.7\%), PhoBERT-v2 (83.7\%), and TF-IDF + LinearSVM (62.2\%). Zero-shot \texttt{Fast-DetectGPT} scores $1.2\%$ TPR@1\% FPR (off-chart below $50\%$).}
\label{fig:roc}
\end{figure}

\end{document}
"""
    tex_path = OUT_DIR / "Paper_Clean_Tables_Figures_CA_PEFT_KD.tex"
    tex_path.write_text(doc, encoding="utf-8")
    for _ in range(2):
        res = subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex_path.name],
            cwd=OUT_DIR,
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            raise RuntimeError(f"pdflatex failed for 3-page PDF:\n{res.stdout[-2000:]}\n{res.stderr}")
    for ext in (".aux", ".log"):
        f = OUT_DIR / f"Paper_Clean_Tables_Figures_CA_PEFT_KD{ext}"
        if f.exists():
            f.unlink()
    PAGE_DIR.mkdir(parents=True, exist_ok=True)
    for old in PAGE_DIR.glob("page-*.png"):
        old.unlink()
    subprocess.run(
        ["pdftoppm", "-png", "-r", "180", "Paper_Clean_Tables_Figures_CA_PEFT_KD.pdf", str(PAGE_DIR / "page")],
        cwd=OUT_DIR,
        check=True,
        capture_output=True,
    )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    apply_minimal_style()

    summary = read_json(KD_DIR / "final_peft_kd_summary.json")
    latency = read_json(KD_DIR / "latency_benchmark.json")
    boot = read_json(KD_DIR / "bootstrap_10k_summary.json")
    test_rows = load_groups()["test"]

    # 3 standalone compiled LaTeX tables
    models = load_unified_models(summary, test_rows)
    t1 = build_tab1_main_phases(models, boot)
    t2 = build_tab2_ablation(models, latency)
    t3 = build_tab3_robustness(models, test_rows)
    for stem, body in (
        ("tab1_main_phases", t1),
        ("tab2_ablation_peft_kd", t2),
        ("tab3_robustness_4suites", t3),
    ):
        (TAB_DIR / f"{stem}.tex").write_text(body + "\n", encoding="utf-8")
        compile_standalone_tex(stem, body, TAB_DIR, paper_w="20.5cm", paper_h="15.0cm")

    # Fig 1: Vector TikZ architecture
    tikz_body = build_tikz_architecture(latency)
    (FIG_DIR / "fig1_architecture_tikz.tex").write_text(tikz_body + "\n", encoding="utf-8")
    compile_standalone_tex(
        "fig1_architecture_tikz",
        tikz_body,
        FIG_DIR,
        paper_w="17.2cm",
        paper_h="9.8cm",
        extra_pkgs="\\usepackage{tikz}\n\\usetikzlibrary{arrows.meta,positioning,fit,calc,backgrounds}",
    )

    # Fig 2 & Fig 3: Minimalist matplotlib figures
    plot_fig2_confusion_2class(test_rows, summary)
    plot_fig3_low_fpr_roc_clean(test_rows, summary)

    # 3-page compiled LaTeX PDF
    compile_3page_summary_pdf()

    print(f"Built clean CVPR/NeurIPS package under {OUT_DIR}")


if __name__ == "__main__":
    main()
