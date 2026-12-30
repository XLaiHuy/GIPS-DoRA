"""Run zero-shot SOTA baselines Z0 (Fast-DetectGPT) and Z1 (Log-Likelihood) on Qwen2.5-3B."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.binary import DATA, OOD, RESULTS, STRESS
from src.binary.dataset import load_groups, read_jsonl
from src.binary.distill import truncate_row_for_short_eval
from src.binary.evaluator import evaluate, per_generator_metrics
from src.binary.fast_detect_gpt import score_fast_detect_gpt
from src.binary.qwen_teacher import QWEN_MODEL_ID, encode_qwen
from src.binary.training import _atomic_write_json


def load_qwen_causal_lm(model_id: str = QWEN_MODEL_ID):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, use_cache=False)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, use_cache=False)
    return model, tokenizer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default=QWEN_MODEL_ID)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    z0_dir = RESULTS / "runs" / "Z0"
    z1_dir = RESULTS / "runs" / "Z1"
    hard_dir = RESULTS / "paper_qwen_kd" / "hard_scores"
    if (
        args.skip_existing
        and (z0_dir / "eval_summary.json").is_file()
        and (z1_dir / "eval_summary.json").is_file()
        and (hard_dir / "Z0.npz").is_file()
        and (hard_dir / "Z1.npz").is_file()
    ):
        print("Skipping Z0/Z1 (already complete)", flush=True)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    groups = load_groups()
    test_rows = groups["test"]
    test_human_rows = [r for r in test_rows if not r["label"]]
    short_rows = [truncate_row_for_short_eval(r, n=2) for r in test_rows]
    adv_path = DATA / "adv_humanized_test.jsonl"
    adv_ai_rows = list(read_jsonl(adv_path))
    adv_eval_rows = test_human_rows + adv_ai_rows
    assert all(r.get("text", "").strip() for r in short_rows + adv_eval_rows), (
        "Empty text detected in hard benchmark evaluation sets"
    )

    print(f"Loading CausalLM {args.model_id} on {device} (batch_size={args.batch_size})...", flush=True)
    model, tokenizer = load_qwen_causal_lm(args.model_id)
    model.to(device).eval()

    splits = ("dev", "test", STRESS, OOD)
    z0_scores, z1_scores = {}, {}
    trunc_rates = {}
    for k in splits:
        print(f"Scoring split={k} ({len(groups[k])} rows)...", flush=True)
        toks, rate = encode_qwen(groups[k], tokenizer)
        trunc_rates[k] = rate
        c, lp = score_fast_detect_gpt(model, toks, tokenizer.pad_token_id, device, args.batch_size)
        z0_scores[k], z1_scores[k] = c, lp

    print(f"Scoring short_2sent ({len(short_rows)} rows)...", flush=True)
    short_toks, _ = encode_qwen(short_rows, tokenizer)
    z0_short, z1_short = score_fast_detect_gpt(model, short_toks, tokenizer.pad_token_id, device, args.batch_size)

    print(f"Scoring adv_humanized ({len(adv_eval_rows)} rows)...", flush=True)
    adv_toks, _ = encode_qwen(adv_eval_rows, tokenizer)
    z0_adv, z1_adv = score_fast_detect_gpt(model, adv_toks, tokenizer.pad_token_id, device, args.batch_size)

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    hard_dir.mkdir(parents=True, exist_ok=True)
    para_idx = [
        i for i, r in enumerate(test_rows)
        if (not r["label"]) or r.get("intervention_type") in ("p_heavy", "p_medium")
    ]
    for code, name, sc_map, sc_short, sc_adv, r_dir in (
        ("Z0", "fast_detect_gpt", z0_scores, z0_short, z0_adv, z0_dir),
        ("Z1", "log_likelihood", z1_scores, z1_short, z1_adv, z1_dir),
    ):
        r_dir.mkdir(parents=True, exist_ok=True)
        np.save(r_dir / "dev_scores.npy", sc_map["dev"].astype(np.float32))
        np.save(r_dir / "test_scores.npy", sc_map["test"].astype(np.float32))
        np.savez_compressed(hard_dir / f"{code}.npz", short_2sent=sc_short, adv_humanized=sc_adv)

        ev = evaluate(groups, sc_map, calibrate_on_dev=True)
        th = float(ev["decision_threshold"])
        _, para_m = per_generator_metrics([test_rows[i] for i in para_idx], sc_map["test"][para_idx], threshold=th)
        _, short_m = per_generator_metrics(short_rows, sc_short, threshold=th)
        _, adv_m = per_generator_metrics(adv_eval_rows, sc_adv, threshold=th)
        payload = {
            "run_id": code,
            "mode": name,
            "backbone": args.model_id,
            "seed": 42,
            "trainable_parameters": 0,
            "truncation_rate": trunc_rates,
            **ev,
            "hard_paraphrase": para_m,
            "hard_short_2sent": short_m,
            "hard_adv_humanized": adv_m,
        }
        _atomic_write_json(r_dir / "eval_summary.json", payload)
        t = payload["test_unseen_mean"]
        print(
            f"DONE {code} ({name}): StdF1={t['macro_f1']:.4f} AUROC={t['auroc']:.4f} "
            f"TPR1={t['tpr_at_1pct_fpr']:.4f} Para={para_m['macro_f1']:.4f} "
            f"Short={short_m['macro_f1']:.4f} Adv={adv_m['macro_f1']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
