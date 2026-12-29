"""Train Qwen2.5-3B Teacher ablation suite: T0 (Frozen+Linear), T1 (LoRA), T2 (DoRA)."""

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.binary import RESULTS
from src.binary.dataset import load_groups
from src.binary.qwen_teacher import (
    QWEN_MODEL_ID,
    QwenBinaryDetector,
    encode_qwen,
    extract_teacher_train_logits,
    load_qwen_backbone,
    train_qwen_teacher,
)
from src.binary.training import _atomic_write_json, select_best_seed_by_dev

TEACHERS = {
    "T0": ("frozen_linear", 1e-3, 16, 1),
    "T1": ("lora", 2e-4, 8, 2),
    "T2": ("dora", 2e-4, 8, 2),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", choices=list(TEACHERS), default=list(TEACHERS))
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--grad-accum", type=int)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--cuda-device", type=int, default=0)
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    device = torch.device(f"cuda:{args.cuda_device}" if torch.cuda.is_available() else "cpu")
    groups = load_groups()
    out_root = RESULTS / "qwen_teachers"
    out_root.mkdir(parents=True, exist_ok=True)

    _, tokenizer = load_qwen_backbone(QWEN_MODEL_ID) if False else (None, None)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(QWEN_MODEL_ID)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    pad_id = tokenizer.pad_token_id
    tokens, rates = {}, {}
    for k, rows in groups.items():
        tokens[k], rates[k] = encode_qwen(rows, tokenizer)
    print("Qwen2.5-3B truncation_rate:", rates, flush=True)

    for tid in args.models:
        mode, lr, def_bs, def_accum = TEACHERS[tid]
        bs = args.batch_size or def_bs
        accum = args.grad_accum or def_accum
        t_dir = out_root / tid
        t_dir.mkdir(parents=True, exist_ok=True)
        for seed in seeds:
            s_dir = t_dir / f"seed_{seed}"
            summary_path = s_dir / "eval_summary.json"
            if args.skip_existing and summary_path.is_file():
                print(f"Skipping {tid} seed={seed}", flush=True)
                continue
            torch.manual_seed(seed)
            np.random.seed(seed)
            random.seed(seed)
            print(
                f"\n=== {tid} ({mode}) seed={seed} lr={lr} bs={bs}x{accum} epochs={args.epochs} ===",
                flush=True,
            )
            encoder, _ = load_qwen_backbone(QWEN_MODEL_ID)
            auto_gc = not (
                device.type == "cuda"
                and torch.cuda.get_device_properties(device).total_memory >= 40 * 1024**3
            )
            print(f"{tid} grad_checkpointing={auto_gc}", flush=True)
            model = QwenBinaryDetector(encoder, mode, seed=seed, grad_checkpointing=auto_gc)
            torch.manual_seed(seed)
            metrics = train_qwen_teacher(
                model,
                tokens,
                groups,
                pad_id,
                s_dir,
                epochs=args.epochs,
                batch_size=bs,
                grad_accum=accum,
                lr=lr,
                device=device,
                eval_batch_size=args.eval_batch_size,
            )
            payload = {
                "run_id": tid,
                "mode": mode,
                "backbone": QWEN_MODEL_ID,
                "seed": seed,
                "train_samples": len(groups["train"]),
                "truncation_rate": rates,
                **metrics,
            }
            _atomic_write_json(summary_path, payload)
            t = payload["test_unseen_mean"]
            p = payload["ai_breakdown"]["ai_paraphrased_recall"]
            print(
                f"DONE {tid}/seed_{seed}: devF1={payload['dev_seen']['macro_f1']:.4f} "
                f"unseenF1={t['macro_f1']:.4f} AUROC={t['auroc']:.4f} "
                f"H_Acc={t['human_acc']:.4f} TPR1={t['tpr_at_1pct_fpr']:.4f} P={p:.4f}",
                flush=True,
            )
            del model, encoder
            if device.type == "cuda":
                torch.cuda.empty_cache()

        best_seed, promoted = select_best_seed_by_dev(t_dir, seeds)
        print(
            f"{tid} SELECTED seed={best_seed} (devF1={promoted['dev_seen']['macro_f1']:.4f}, "
            f"unseenF1={promoted['test_unseen_mean']['macro_f1']:.4f})",
            flush=True,
        )

        # Export train-only logits from winning checkpoint for T0 and T2
        if tid in ("T0", "T2"):
            logits_path = t_dir / "teacher_train_logits.npy"
            if not (args.skip_existing and logits_path.is_file()):
                print(f"Extracting teacher_train_logits -> {logits_path}", flush=True)
                encoder, _ = load_qwen_backbone(QWEN_MODEL_ID)
                model = QwenBinaryDetector(encoder, mode, seed=best_seed, grad_checkpointing=False)
                ckpt = t_dir / f"seed_{best_seed}" / "best.pt"
                model.load_state_dict(
                    torch.load(ckpt, weights_only=True, map_location="cpu"), strict=False
                )
                model.to(device)
                train_logits = extract_teacher_train_logits(
                    model, tokens["train"], pad_id, device, batch_size=args.eval_batch_size
                )
                tmp = logits_path.with_suffix(".tmp.npy")
                np.save(tmp, train_logits)
                tmp.replace(logits_path)
                print(
                    f"Saved {logits_path} shape={train_logits.shape} "
                    f"min={train_logits.min():.2f} max={train_logits.max():.2f}",
                    flush=True,
                )
                del model, encoder
                if device.type == "cuda":
                    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
