"""Unified evaluator & table/figure builder for Qwen2.5-3B -> CA-PEFT-KD + 4 CS Test Suites."""

import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.binary import DATA, OOD, RESULTS, STRESS
from src.binary.dataset import load_groups, read_jsonl
from src.binary.distill import AllLayerDoRAPhoBERT, truncate_row_for_short_eval
from src.binary.encoding import autocast, encode, load_backbone
from src.binary.evaluator import document_cluster_bootstrap, metrics, per_generator_metrics
from src.binary.models import BinaryPEFTDetector, HybridTFIDFPhoBERT, PassageBiLSTM, PassageTextCNN
from src.binary.qwen_teacher import QWEN_MODEL_ID, QwenBinaryDetector, encode_qwen, load_qwen_backbone, predict_qwen
from src.binary.training import predict

OUT_DIR = RESULTS / "paper_qwen_kd"
FIG_DIR = OUT_DIR / "figures"
COLORS = ("#475569", "#0F766E", "#D97706", "#1D4ED8", "#7C3AED")


def read_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def save_fig(fig, name: str):
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"{name}.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def write_md_and_tex(stem: str, title: str, header: list[str], rows: list[list[str]], align: str):
    md = [f"# {title}\n\n", "| " + " | ".join(header) + " |\n"]
    md.append("| " + " | ".join("---" if a == "l" else "---:" for a in align) + " |\n")
    for r in rows:
        md.append("| " + " | ".join(r) + " |\n")
    (OUT_DIR / f"{stem}.md").write_text("".join(md), encoding="utf-8")

    tex = [f"\\begin{{tabular}}{{{align}}}", "\\hline"]
    for i, r in enumerate([header, *rows]):
        clean = [c.replace("%", r"\%").replace("_", r"\_").replace("±", r"$\pm$").replace("Δ", r"$\Delta$") for c in r]
        tex.append(" & ".join(clean) + r" \\")
        if i == 0:
            tex.append("\\hline")
    tex.extend(["\\hline", "\\end{tabular}"])
    (OUT_DIR / f"{stem}.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")


def locate_model(code: str):
    if code in ("T0", "T1", "T2"):
        return RESULTS / "qwen_teachers" / code
    if code == "S2":
        return RESULTS / "runs" / "R16a"
    return RESULTS / "runs" / code


def score_model_on_rows(code: str, model_dir: Path, summary: dict, rows_dict: dict, device: torch.device, caches: dict):
    """Score arbitrary eval sets (short_2sent, adv_test, etc.) using saved checkpoint."""
    seed = int(summary["seed"])
    ckpt_dir = model_dir if code == "R01" else (model_dir / f"seed_{seed}")
    if code == "R01":
        lex = joblib.load(ckpt_dir / "lexical.joblib")
        return {k: np.asarray(lex.decision_function([r["text"] for r in rs]), dtype=np.float32) for k, rs in rows_dict.items()}
    if code in ("R02", "R03"):
        vocab = read_json(ckpt_dir / "vocab.json")
        model = PassageTextCNN(len(vocab) + 2) if code == "R02" else PassageBiLSTM(len(vocab) + 2)
        model.load_state_dict(torch.load(ckpt_dir / "best.pt", weights_only=True, map_location="cpu"), strict=False)
        model.to(device)
        out = {}
        for k, rs in rows_dict.items():
            toks = [torch.tensor([vocab.get(w, 1) for w in r["text"].split()] or [1], dtype=torch.long) for r in rs]
            out[k] = predict(model, (toks, None), 0, device, 64)
        del model
        return out
    if code in ("T0", "T1", "T2"):
        if "qwen_tok" not in caches:
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(QWEN_MODEL_ID)
            if tok.pad_token_id is None:
                tok.pad_token = tok.eos_token
            tok.padding_side = "right"
            caches["qwen_tok"] = tok
        tok = caches["qwen_tok"]
        enc, _ = load_qwen_backbone(QWEN_MODEL_ID)
        model = QwenBinaryDetector(enc, summary["mode"], seed=seed, grad_checkpointing=False)
        model.load_state_dict(torch.load(ckpt_dir / "best.pt", weights_only=True, map_location="cpu"), strict=False)
        model.to(device)
        out = {}
        for k, rs in rows_dict.items():
            toks, _ = encode_qwen(rs, tok)
            out[k] = predict_qwen(model, toks, tok.pad_token_id, device, batch_size=32)
        del model, enc
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return out

    # PhoBERT-v2 models (R04, R05, R16, R16a/S2, S0, S1, S3, S4)
    if "phobert_tok" not in caches:
        _, tok = load_backbone("phobert")
        caches["phobert_tok"] = tok
    tok = caches["phobert_tok"]
    enc, _ = load_backbone("phobert")
    if code == "R05":
        model = HybridTFIDFPhoBERT(enc)
        lex = joblib.load(ckpt_dir / "lexical.joblib")
    elif code == "S4":
        model = AllLayerDoRAPhoBERT(enc, seed=seed)
        lex = None
    else:
        model = BinaryPEFTDetector(enc, "full_ft")
        lex = None
    model.load_state_dict(torch.load(ckpt_dir / "best.pt", weights_only=True, map_location="cpu"), strict=False)
    model.to(device)
    out = {}
    for k, rs in rows_dict.items():
        toks, _ = encode(rs, "phobert", tok)
        feats = None
        if lex is not None:
            x = lex.transform([r["text"] for r in rs])
            feats = torch.from_numpy(np.pad(x, ((0, 0), (0, 256 - x.shape[1])))).float()
        out[k] = predict(model, (toks, feats), tok.pad_token_id, device, 32)
    del model, enc
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def benchmark_latency(device: torch.device, sample_rows: list[dict], caches: dict):
    """Measure GPU inference speed (ms/passage) for T2 Qwen2.5-3B vs S3 PhoBERT-v2."""
    if device.type != "cuda":
        return None
    res = {}
    batch_rows = sample_rows[:256]
    # PhoBERT-v2
    enc_p, tok_p = load_backbone("phobert")
    m_p = BinaryPEFTDetector(enc_p, "full_ft").to(device).eval()
    toks_p, _ = encode(batch_rows, "phobert", tok_p)
    _ = predict(m_p, (toks_p[:32], None), tok_p.pad_token_id, device, 32)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    _ = predict(m_p, (toks_p, None), tok_p.pad_token_id, device, 32)
    torch.cuda.synchronize()
    dt_p = time.perf_counter() - t0
    res["phobert_v2"] = {
        "total_params": sum(p.numel() for p in m_p.parameters()),
        "ms_per_passage": round(1000.0 * dt_p / len(batch_rows), 3),
        "passages_per_sec": round(len(batch_rows) / dt_p, 1),
    }
    del m_p, enc_p
    torch.cuda.empty_cache()

    # Qwen2.5-3B DoRA
    if (RESULTS / "qwen_teachers" / "T2" / "eval_summary.json").is_file():
        enc_q, tok_q = load_qwen_backbone(QWEN_MODEL_ID)
        m_q = QwenBinaryDetector(enc_q, "dora", grad_checkpointing=False).to(device).eval()
        toks_q, _ = encode_qwen(batch_rows, tok_q)
        _ = predict_qwen(m_q, toks_q[:32], tok_q.pad_token_id, device, 32)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = predict_qwen(m_q, toks_q, tok_q.pad_token_id, device, 32)
        torch.cuda.synchronize()
        dt_q = time.perf_counter() - t0
        res["qwen25_3b_dora"] = {
            "total_params": sum(p.numel() for p in m_q.parameters()),
            "ms_per_passage": round(1000.0 * dt_q / len(batch_rows), 3),
            "passages_per_sec": round(len(batch_rows) / dt_q, 1),
        }
        res["speedup_x"] = round(dt_q / max(dt_p, 1e-6), 2)
        res["size_compression_x"] = round(
            res["qwen25_3b_dora"]["total_params"] / res["phobert_v2"]["total_params"], 2
        )
        del m_q, enc_q
        torch.cuda.empty_cache()
    return res


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    groups = load_groups()
    test_rows = groups["test"]
    test_human_rows = [r for r in test_rows if not r["label"]]
    short_rows = [truncate_row_for_short_eval(r, n=2) for r in test_rows]
    adv_path = DATA / "adv_humanized_test.jsonl"
    adv_ai_rows = list(read_jsonl(adv_path)) if adv_path.is_file() else []
    adv_eval_rows = test_human_rows + adv_ai_rows if adv_ai_rows else []

    extra_sets = {"short_2sent": short_rows}
    if adv_eval_rows:
        extra_sets["adv_humanized"] = adv_eval_rows
    assert all(r.get("text", "").strip() for rs in extra_sets.values() for r in rs), (
        "Empty text detected in hard benchmark evaluation sets"
    )

    all_codes = ("R01", "R02", "R03", "R04", "R05", "T0", "T1", "T2", "S0", "S1", "S2", "S3", "S4", "R16")
    labels_pretty = {
        "R01": "TF-IDF + SVM",
        "R02": "TextCNN",
        "R03": "BiLSTM",
        "R04": "PhoBERT-v2",
        "R05": "Hybrid PhoBERT",
        "T0": "Qwen2.5-3B Frozen+Linear",
        "T1": "Qwen2.5-3B + LoRA",
        "T2": "Qwen2.5-3B + DoRA",
        "S0": "CA-KD from Qwen-Frozen",
        "S1": "Vanilla PEFT-KD (no pair)",
        "S2": "Pair-Only (no Teacher)",
        "S3": "CA-PEFT-KD (Ours)",
        "S4": "Student 12L-DoRA + CA-KD",
        "R16": "Draft: GIPS-PairPhoBERT",
    }

    caches = {}
    records = {}
    score_cache_dir = OUT_DIR / "hard_scores"
    score_cache_dir.mkdir(exist_ok=True)

    for code in all_codes:
        mdir = locate_model(code)
        sp = mdir / "eval_summary.json"
        if not sp.is_file():
            continue
        summary = read_json(sp)
        th = float(summary.get("decision_threshold", 0.0))
        test_scores = np.load(mdir / "test_scores.npy")

        # Leave-Out Qwen3.8-27B check
        no_qwen_idx = [i for i, r in enumerate(test_rows) if r.get("model_name") != "Qwen/Qwen3.8-27B"]
        _, no_qwen_mean = per_generator_metrics([test_rows[i] for i in no_qwen_idx], test_scores[no_qwen_idx], threshold=th)

        # Hard-Paraphrase (Human vs P_heavy + P_medium)
        para_idx = [i for i, r in enumerate(test_rows) if (not r["label"]) or r.get("intervention_type") in ("p_heavy", "p_medium")]
        _, para_mean = per_generator_metrics([test_rows[i] for i in para_idx], test_scores[para_idx], threshold=th)

        # Score Short-2sent & Adversarial (with caching)
        cache_file = score_cache_dir / f"{code}.npz"
        if cache_file.is_file():
            sc_extra = dict(np.load(cache_file))
        else:
            print(f"Scoring {code} on hard benchmarks ({list(extra_sets)})...", flush=True)
            sc_extra = score_model_on_rows(code, mdir, summary, extra_sets, device, caches)
            np.savez_compressed(cache_file, **sc_extra)

        _, short_mean = per_generator_metrics(short_rows, sc_extra["short_2sent"], threshold=th)
        adv_mean = None
        if adv_eval_rows and "adv_humanized" in sc_extra:
            _, adv_mean = per_generator_metrics(adv_eval_rows, sc_extra["adv_humanized"], threshold=th)

        records[code] = {
            "summary": summary,
            "threshold": th,
            "test_scores": test_scores,
            "no_qwen_f1": no_qwen_mean["macro_f1"],
            "hard_paraphrase": para_mean,
            "hard_short_2sent": short_mean,
            "hard_adv_humanized": adv_mean,
        }

    latency = benchmark_latency(device, test_rows, caches)
    if latency:
        (OUT_DIR / "latency_benchmark.json").write_text(json.dumps(latency, indent=2), encoding="utf-8")

    # 1. PAPER_MAIN_TABLE (6 models x 5 core metrics)
    main_codes = [c for c in ("R01", "R02", "R03", "R04", "R05", "S3") if c in records]
    main_rows = []
    for c in main_codes:
        t = records[c]["summary"]["test_unseen_mean"]
        p = records[c]["summary"]["ai_breakdown"]["ai_paraphrased_recall"]
        main_rows.append([f"{c} {labels_pretty[c]}", f"{t['macro_f1']:.4f}", f"{t['auroc']:.4f}", f"{t['human_acc']:.4f}", f"{t['tpr_at_1pct_fpr']:.4f}", f"{p:.4f}"])
    write_md_and_tex(
        "PAPER_MAIN_TABLE",
        "Main Results (Standard Test, 9 Unseen LLMs, Dev-Calibrated Threshold)",
        ["Model", "Unseen F1", "AUROC", "Human Acc", "TPR@1% FPR", "AI viết lại (P)"],
        main_rows,
        "lrrrrr",
    )

    # 2. PAPER_TEACHER_ABLATION (T0 vs T1 vs T2 + Leave-Out Qwen3.8)
    t_rows = []
    for c in ("T0", "T1", "T2"):
        if c not in records:
            continue
        s = records[c]["summary"]
        t = s["test_unseen_mean"]
        p = s["ai_breakdown"]["ai_paraphrased_recall"]
        params = s.get("trainable_parameters", 0)
        t_rows.append([
            f"{c} {labels_pretty[c]}",
            f"{params:,}",
            f"{t['macro_f1']:.4f}",
            f"{records[c]['no_qwen_f1']:.4f}",
            f"{t['auroc']:.4f}",
            f"{t['tpr_at_1pct_fpr']:.4f}",
            f"{p:.4f}",
        ])
    write_md_and_tex(
        "PAPER_TEACHER_ABLATION",
        "Qwen2.5-3B Teacher Ablation (Frozen vs LoRA vs DoRA + Leave-Out Qwen3.8)",
        ["Teacher", "Trainable Params", "Unseen F1", "No-Qwen3.8 F1", "AUROC", "TPR@1% FPR", "AI viết lại (P)"],
        t_rows,
        "lrrrrrr",
    )

    # 3. PAPER_DISTILL_ABLATION (R04, S0, S1, S2, S3, S4, R16)
    d_rows = []
    for c in ("R04", "S0", "S1", "S2", "S3", "S4", "R16"):
        if c not in records:
            continue
        s = records[c]["summary"]
        t = s["test_unseen_mean"]
        p = s["ai_breakdown"]["ai_paraphrased_recall"]
        d_rows.append([
            f"{c} {labels_pretty[c]}",
            f"{t['macro_f1']:.4f}",
            f"{t['auroc']:.4f}",
            f"{t['human_acc']:.4f}",
            f"{t['tpr_at_1pct_fpr']:.4f}",
            f"{p:.4f}",
        ])
    write_md_and_tex(
        "PAPER_DISTILL_ABLATION",
        "Distillation & Student Ablation (PhoBERT-v2) + Draft R16 Comparison",
        ["Variant", "Unseen F1", "AUROC", "Human Acc", "TPR@1% FPR", "AI viết lại (P)"],
        d_rows,
        "lrrrrr",
    )

    # 4. PAPER_HARD_BENCHMARKS (4 suites side by side)
    h_rows = []
    for c in ("R01", "R02", "R03", "R04", "R05", "T0", "T1", "T2", "S0", "S1", "S2", "S3", "S4", "R16"):
        if c not in records:
            continue
        r = records[c]
        std_f1 = r["summary"]["test_unseen_mean"]["macro_f1"]
        para_f1 = r["hard_paraphrase"]["macro_f1"]
        short_f1 = r["hard_short_2sent"]["macro_f1"]
        adv_f1 = f"{r['hard_adv_humanized']['macro_f1']:.4f}" if r["hard_adv_humanized"] else "--"
        pl = r["summary"]["stress_test_p_light"]["ai_recall"]
        h_rows.append([f"{c} {labels_pretty[c]}", f"{std_f1:.4f}", f"{para_f1:.4f}", f"{short_f1:.4f}", adv_f1, f"{pl:.4f}"])
    write_md_and_tex(
        "PAPER_HARD_BENCHMARKS",
        "Hard CS Benchmarks (Standard vs Paraphrase-Only vs Short 2-Sent vs Adversarial Humanized)",
        ["Model", "Standard F1", "Hard-Para F1", "Short-2Sent F1", "Adv-Humanized F1", "Stress p_light"],
        h_rows,
        "lrrrrr",
    )

    # Figures
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
    if main_codes:
        series = [
            ("Standard F1", [records[c]["summary"]["test_unseen_mean"]["macro_f1"] for c in main_codes], COLORS[3]),
            ("Hard-Paraphrase F1", [records[c]["hard_paraphrase"]["macro_f1"] for c in main_codes], COLORS[1]),
            ("Short-2Sent F1", [records[c]["hard_short_2sent"]["macro_f1"] for c in main_codes], COLORS[2]),
        ]
        if all(records[c]["hard_adv_humanized"] is not None for c in main_codes):
            series.append(
                ("Adv-Humanized F1", [records[c]["hard_adv_humanized"]["macro_f1"] for c in main_codes], COLORS[4])
            )
        fig, ax = plt.subplots(figsize=(11.5, 5.2), layout="constrained")
        x = np.arange(len(main_codes))
        n_s = len(series)
        w = 0.20 if n_s == 4 else 0.25
        offset_center = (n_s - 1) / 2.0
        all_vals = [v for _, vals, _ in series for v in vals]
        for k, (name, vals, col) in enumerate(series):
            bars = ax.bar(x + (k - offset_center) * w, vals, w * 0.94, label=name, color=col)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=6.8 if n_s == 4 else 7.2, rotation=90)
        ax.set_xticks(x, [f"{c}\n{labels_pretty[c]}" for c in main_codes], fontsize=8.3)
        ax.set_ylim(min(0.55, max(0.0, min(all_vals) - 0.08)), 1.09)
        ax.set_ylabel("Macro-F1 (9 Unseen LLMs)")
        ax.set_title("Main Progression Across Standard & Hard CS Benchmarks", fontweight="bold")
        ax.grid(axis="y", alpha=0.25, linestyle="--")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=n_s, frameon=False)
        save_fig(fig, "fig1_main_standard_vs_hard")

    # Summary JSON dump
    dump = {
        "latency": latency,
        "models": {
            c: {
                "threshold": r["threshold"],
                "standard": r["summary"]["test_unseen_mean"],
                "ai_paraphrased_recall": r["summary"]["ai_breakdown"]["ai_paraphrased_recall"],
                "no_qwen_f1": r["no_qwen_f1"],
                "hard_paraphrase": r["hard_paraphrase"],
                "hard_short_2sent": r["hard_short_2sent"],
                "hard_adv_humanized": r["hard_adv_humanized"],
            }
            for c, r in records.items()
        },
    }
    (OUT_DIR / "final_peft_kd_summary.json").write_text(json.dumps(dump, indent=2), encoding="utf-8")
    print(f"Saved paper_qwen_kd outputs under {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
