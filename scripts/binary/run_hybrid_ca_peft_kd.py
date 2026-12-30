"""Extract T1 (Qwen2.5-3B LoRA) logits and train S5 (Hybrid TF-IDF + PhoBERT CA-PEFT-KD)."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import joblib
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.binary import DATA, RESULTS
from src.binary.dataset import load_groups, read_jsonl
from src.binary.distill import (
    DEFAULT_KD_BETA,
    DEFAULT_KD_TEMP,
    DEFAULT_PAIR_GAMMA,
    train_distill,
    truncate_row_for_short_eval,
)
from src.binary.encoding import encode, load_backbone
from src.binary.evaluator import evaluate, per_generator_metrics
from src.binary.models import HybridTFIDFPhoBERT, fit_lexical
from src.binary.qwen_teacher import (
    QWEN_MODEL_ID,
    QwenBinaryDetector,
    encode_qwen,
    extract_teacher_train_logits,
    load_qwen_backbone,
)
from src.binary.training import (
    _atomic_write_json,
    build_train_pair_index,
    predict,
    select_best_seed_by_dev,
)


def ensure_t1_train_logits(groups: dict, device: torch.device, batch_size: int = 32) -> np.ndarray:
    t1_dir = RESULTS / "qwen_teachers" / "T1"
    logits_path = t1_dir / "teacher_train_logits.npy"
    if logits_path.is_file():
        print(f"Found cached T1 train logits: {logits_path}", flush=True)
        return np.load(logits_path)

    summary = json.loads((t1_dir / "eval_summary.json").read_text(encoding="utf-8"))
    seed = int(summary["seed"])
    ckpt_path = t1_dir / f"seed_{seed}" / "best.pt"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Missing T1 checkpoint: {ckpt_path}")

    print(f"Extracting T1 (LoRA seed={seed}) train logits from {ckpt_path}...", flush=True)
    enc, tok = load_qwen_backbone(QWEN_MODEL_ID)
    model = QwenBinaryDetector(enc, "lora", seed=seed, grad_checkpointing=False)
    state = torch.load(ckpt_path, weights_only=True, map_location="cpu")
    model.load_state_dict(state, strict=False)
    model.to(device).eval()
    train_toks, _ = encode_qwen(groups["train"], tok)
    logits = extract_teacher_train_logits(model, train_toks, tok.pad_token_id, device, batch_size=batch_size)
    np.save(logits_path, logits)
    print(f"Saved T1 train logits {logits.shape} -> {logits_path}", flush=True)
    del model, enc
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return logits


def load_or_fit_svd(train_rows: list[dict], seed: int):
    cache_dir = RESULTS / "lexical_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    svd_cache = cache_dir / f"svd_seed_{seed}.joblib"
    if svd_cache.is_file():
        print(f"Loading cached SVD pipeline: {svd_cache}", flush=True)
        return joblib.load(svd_cache)
    print(f"Fitting Train-only TF-IDF+SVD pipeline (seed={seed})...", flush=True)
    lexical = fit_lexical(train_rows, svd=True, seed=seed)
    tmp = svd_cache.with_suffix(".tmp.joblib")
    joblib.dump(lexical, tmp)
    tmp.replace(svd_cache)
    return lexical


def transform_svd_256(lexical, rows: list[dict]) -> torch.Tensor:
    x = lexical.transform([r["text"] for r in rows])
    return torch.from_numpy(np.pad(x, ((0, 0), (0, 256 - x.shape[1])))).float()


def starts_trong(row: dict) -> bool:
    t = row["text"].strip()
    return t.startswith("Trong ") or t.startswith("Trong,")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-teacher-batch-size", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=DEFAULT_KD_TEMP)
    parser.add_argument("--kd-beta", type=float, default=DEFAULT_KD_BETA)
    parser.add_argument("--pair-gamma", type=float, default=DEFAULT_PAIR_GAMMA)
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    groups = load_groups()
    pair_index = build_train_pair_index(groups["train"])
    t1_logits = ensure_t1_train_logits(groups, device, batch_size=args.eval_teacher_batch_size)

    _, tokenizer = load_backbone("phobert")
    pad = tokenizer.pad_token_id
    tokens, rates = {}, {}
    for k, rows in groups.items():
        tokens[k], rates[k] = encode(rows, "phobert", tokenizer)
    print(f"Loaded {len(pair_index)} Train pairs | PhoBERT truncation_rate={rates}", flush=True)

    r_dir = RESULTS / "runs" / "S5"
    r_dir.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        s_dir = r_dir / f"seed_{seed}"
        if args.skip_existing and (s_dir / "eval_summary.json").is_file():
            print(f"Skipping S5 seed={seed}", flush=True)
            continue
        s_dir.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)

        lexical = load_or_fit_svd(groups["train"], seed)
        joblib.dump(lexical, s_dir / "lexical.joblib")
        datasets = {k: (tokens[k], transform_svd_256(lexical, rows)) for k, rows in groups.items()}
        del lexical

        encoder, _ = load_backbone("phobert")
        model = HybridTFIDFPhoBERT(encoder)
        torch.manual_seed(seed)
        print(f"\n=== S5 Hybrid CA-PEFT-KD (teacher=T1 LoRA, beta={args.kd_beta}, gamma={args.pair_gamma}) seed={seed} ===", flush=True)
        scores, hist = train_distill(
            model,
            datasets,
            groups,
            pad,
            s_dir,
            args,
            lr=2e-5,
            teacher_train_logits=t1_logits,
            patience=2,
            temperature=args.temperature,
            kd_beta=args.kd_beta,
            pair_gamma=args.pair_gamma,
            pair_index=pair_index,
            device=device,
        )
        np.save(s_dir / "dev_scores.npy", np.asarray(scores["dev"], dtype=np.float32))
        np.save(s_dir / "test_scores.npy", np.asarray(scores["test"], dtype=np.float32))
        payload = {
            "run_id": "S5",
            "teacher_id": "T1",
            "student_arch": "hybrid_tf_idf_phobert",
            "backbone": "vinai/phobert-base-v2",
            "seed": seed,
            "train_samples": len(groups["train"]),
            "truncation_rate": rates,
            **hist,
            **evaluate(groups, scores, calibrate_on_dev=True),
        }
        _atomic_write_json(s_dir / "eval_summary.json", payload)
        t = payload["test_unseen_mean"]
        p = payload["ai_breakdown"]["ai_paraphrased_recall"]
        print(
            f"DONE S5/seed_{seed}: devF1={payload['dev_seen']['macro_f1']:.4f} "
            f"unseenF1={t['macro_f1']:.4f} AUROC={t['auroc']:.4f} "
            f"H_Acc={t['human_acc']:.4f} TPR1={t['tpr_at_1pct_fpr']:.4f} P={p:.4f}",
            flush=True,
        )
        del model, encoder
        if device.type == "cuda":
            torch.cuda.empty_cache()

    best_seed, promoted = select_best_seed_by_dev(r_dir, seeds)
    print(
        f"S5 SELECTED seed={best_seed} (devF1={promoted['dev_seen']['macro_f1']:.4f}, "
        f"unseenF1={promoted['test_unseen_mean']['macro_f1']:.4f})",
        flush=True,
    )

    # Hard benchmarks + Shortcut audits on winning S5
    test_rows = groups["test"]
    test_human_rows = [r for r in test_rows if not r["label"]]
    short_rows = [truncate_row_for_short_eval(r, n=2) for r in test_rows]
    adv_ai_rows = list(read_jsonl(DATA / "adv_humanized_test.jsonl"))
    adv_eval_rows = test_human_rows + adv_ai_rows
    assert all(r.get("text", "").strip() for r in short_rows + adv_eval_rows), (
        "Empty text detected in hard benchmark evaluation sets"
    )

    best_dir = r_dir / f"seed_{best_seed}"
    lexical = joblib.load(best_dir / "lexical.joblib")
    enc, _ = load_backbone("phobert")
    model = HybridTFIDFPhoBERT(enc)
    model.load_state_dict(torch.load(best_dir / "best.pt", weights_only=True, map_location="cpu"), strict=False)
    model.to(device).eval()

    short_toks, _ = encode(short_rows, "phobert", tokenizer)
    adv_toks, _ = encode(adv_eval_rows, "phobert", tokenizer)
    sc_short = predict(model, (short_toks, transform_svd_256(lexical, short_rows)), pad, device, 32)
    sc_adv = predict(model, (adv_toks, transform_svd_256(lexical, adv_eval_rows)), pad, device, 32)
    hard_dir = RESULTS / "paper_qwen_kd" / "hard_scores"
    hard_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(hard_dir / "S5.npz", short_2sent=sc_short, adv_humanized=sc_adv)

    th = float(promoted["decision_threshold"])
    sc_test = np.load(r_dir / "test_scores.npy")
    para_idx = [
        i for i, r in enumerate(test_rows)
        if (not r["label"]) or r.get("intervention_type") in ("p_heavy", "p_medium")
    ]
    no_qwen_idx = [i for i, r in enumerate(test_rows) if r.get("model_name") != "Qwen/Qwen3.8-27B"]
    no_trong_idx = [i for i, r in enumerate(test_rows) if not starts_trong(r)]
    len_mid_idx = [i for i, r in enumerate(test_rows) if 80 <= len(r["text"].split()) <= 140]

    _, para_m = per_generator_metrics([test_rows[i] for i in para_idx], sc_test[para_idx], threshold=th)
    _, short_m = per_generator_metrics(short_rows, sc_short, threshold=th)
    _, adv_m = per_generator_metrics(adv_eval_rows, sc_adv, threshold=th)
    _, noq_m = per_generator_metrics([test_rows[i] for i in no_qwen_idx], sc_test[no_qwen_idx], threshold=th)
    _, nt_m = per_generator_metrics([test_rows[i] for i in no_trong_idx], sc_test[no_trong_idx], threshold=th)
    _, lm_m = per_generator_metrics([test_rows[i] for i in len_mid_idx], sc_test[len_mid_idx], threshold=th)

    hard_summary = {
        "run_id": "S5",
        "selected_seed": best_seed,
        "threshold": th,
        "standard": promoted["test_unseen_mean"],
        "ai_paraphrased_recall": promoted["ai_breakdown"]["ai_paraphrased_recall"],
        "hard_paraphrase": para_m,
        "hard_short_2sent": short_m,
        "hard_adv_humanized": adv_m,
        "no_qwen38_f1": noq_m["macro_f1"],
        "no_trong_f1": nt_m["macro_f1"],
        "len_80_140_f1": lm_m["macro_f1"],
    }
    _atomic_write_json(r_dir / "hard_eval_summary.json", hard_summary)
    print(
        f"S5 HARD SUMMARY: Std={hard_summary['standard']['macro_f1']:.4f} "
        f"Para={para_m['macro_f1']:.4f} Short={short_m['macro_f1']:.4f} "
        f"Adv={adv_m['macro_f1']:.4f} NoTrong={nt_m['macro_f1']:.4f} "
        f"Len80-140={lm_m['macro_f1']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
