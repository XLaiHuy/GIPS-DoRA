"""Train CA-PEFT-KD Student suite on PhoBERT-v2: S0 (from T0), S1 (Vanilla KD), S3 (Ours), S4 (12L DoRA)."""

import argparse
import json
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.binary import RESULTS
from src.binary.dataset import load_groups
from src.binary.distill import (
    DEFAULT_KD_BETA,
    DEFAULT_KD_TEMP,
    DEFAULT_PAIR_GAMMA,
    AllLayerDoRAPhoBERT,
    train_distill,
)
from src.binary.encoding import encode, load_backbone
from src.binary.evaluator import evaluate
from src.binary.models import BinaryPEFTDetector
from src.binary.training import _atomic_write_json, build_train_pair_index, select_best_seed_by_dev

STUDENTS = {
    "S0": ("T0", "full_ft", True, 2e-5),
    "S1": ("T2", "full_ft", False, 2e-5),
    "S3": ("T2", "full_ft", True, 2e-5),
    "S4": ("T2", "all_layer_dora", True, 2e-4),
}


def run_one_student(sid, seed, teacher_logits, tokens, rates, pad, pair_index, groups, args, device, out_dir, kd_beta, pair_gamma):
    teacher_id, student_arch, use_pair, lr = STUDENTS[sid]
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    encoder, _ = load_backbone("phobert")
    model = (
        AllLayerDoRAPhoBERT(encoder, seed=seed)
        if student_arch == "all_layer_dora"
        else BinaryPEFTDetector(encoder, "full_ft")
    )
    datasets = {k: (v, None) for k, v in tokens.items()}
    torch.manual_seed(seed)
    scores, hist = train_distill(
        model,
        datasets,
        groups,
        pad,
        out_dir,
        args,
        lr,
        teacher_logits,
        patience=2,
        temperature=args.temperature,
        kd_beta=kd_beta,
        pair_gamma=pair_gamma if use_pair else 0.0,
        pair_index=pair_index if use_pair else None,
        device=device,
    )
    np.save(out_dir / "dev_scores.npy", np.asarray(scores["dev"], dtype=np.float32))
    np.save(out_dir / "test_scores.npy", np.asarray(scores["test"], dtype=np.float32))
    payload = {
        "run_id": sid,
        "teacher_id": teacher_id,
        "student_arch": student_arch,
        "backbone": "vinai/phobert-base-v2",
        "seed": seed,
        "train_samples": len(groups["train"]),
        "truncation_rate": rates,
        **hist,
        **evaluate(groups, scores, calibrate_on_dev=True),
    }
    _atomic_write_json(out_dir / "eval_summary.json", payload)
    del model, encoder
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", choices=list(STUDENTS), default=list(STUDENTS))
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--temperature", type=float, default=DEFAULT_KD_TEMP)
    parser.add_argument("--kd-beta", type=float, default=DEFAULT_KD_BETA)
    parser.add_argument("--pair-gamma", type=float, default=DEFAULT_PAIR_GAMMA)
    parser.add_argument("--dev-hparam-check", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    groups = load_groups()
    pair_index = build_train_pair_index(groups["train"])
    print(f"Loaded {len(pair_index)} Train counterfactual pairs", flush=True)

    _, tokenizer = load_backbone("phobert")
    pad = tokenizer.pad_token_id
    tokens, rates = {}, {}
    for k, rows in groups.items():
        tokens[k], rates[k] = encode(rows, "phobert", tokenizer)
    print("PhoBERT-v2 truncation_rate:", rates, flush=True)

    # Cache loaded teacher logits
    teacher_logits_map = {}
    for tid in {STUDENTS[m][0] for m in args.models}:
        p = RESULTS / "qwen_teachers" / tid / "teacher_train_logits.npy"
        if not p.is_file():
            raise FileNotFoundError(f"Missing teacher logits: {p}")
        teacher_logits_map[tid] = np.load(p)

    kd_beta, pair_gamma = args.kd_beta, args.pair_gamma
    paper_dir = RESULTS / "paper_qwen_kd"
    paper_dir.mkdir(parents=True, exist_ok=True)
    if args.dev_hparam_check and "S3" in args.models:
        cands = [(0.5, 0.5, "b0.5_g0.5"), (0.5, 0.25, "b0.5_g0.25")]
        records = []
        for b, g, tag in cands:
            cdir = RESULTS / "kd_hparam_check" / tag
            print(f"\n=== DEV KD CHECK {tag} (beta={b}, gamma={g}, seed=42) ===", flush=True)
            res = run_one_student(
                "S3", 42, teacher_logits_map["T2"], tokens, rates, pad, pair_index, groups, args, device, cdir, b, g
            )
            dv = res["dev_seen"]
            print(f"DEV_ONLY {tag}: dev_macro_f1={dv['macro_f1']:.5f} dev_auroc={dv['auroc']:.5f}", flush=True)
            records.append(
                {
                    "tag": tag,
                    "kd_beta": b,
                    "pair_gamma": g,
                    "dev_macro_f1": dv["macro_f1"],
                    "dev_auroc": dv["auroc"],
                    "dir": str(cdir),
                }
            )
        records.sort(key=lambda r: (r["dev_macro_f1"], r["dev_auroc"]), reverse=True)
        winner = records[0]
        kd_beta, pair_gamma = winner["kd_beta"], winner["pair_gamma"]
        _atomic_write_json(
            paper_dir / "dev_kd_hparams.json",
            {
                "selected_by": "dev_seen_macro_f1_tiebreak_dev_auroc",
                "winner": winner,
                "candidates": records,
            },
        )
        dst = RESULTS / "runs" / "S3" / "seed_42"
        dst.mkdir(parents=True, exist_ok=True)
        for fname in ("best.pt", "dev_scores.npy", "test_scores.npy", "eval_summary.json"):
            shutil.copy2(Path(winner["dir"]) / fname, dst / fname)
        print(f"PROMOTED {winner['tag']} -> {dst}", flush=True)

    for sid in args.models:
        tid = STUDENTS[sid][0]
        r_dir = RESULTS / "runs" / sid
        r_dir.mkdir(parents=True, exist_ok=True)
        for seed in seeds:
            s_dir = r_dir / f"seed_{seed}"
            if args.skip_existing and (s_dir / "eval_summary.json").is_file():
                print(f"Skipping {sid} seed={seed}", flush=True)
                continue
            print(f"\n=== {sid} (teacher={tid}, beta={kd_beta}, gamma={pair_gamma if STUDENTS[sid][2] else 0.0}) seed={seed} ===", flush=True)
            res = run_one_student(
                sid, seed, teacher_logits_map[tid], tokens, rates, pad, pair_index, groups, args, device, s_dir, kd_beta, pair_gamma
            )
            t = res["test_unseen_mean"]
            p = res["ai_breakdown"]["ai_paraphrased_recall"]
            print(
                f"DONE {sid}/seed_{seed}: devF1={res['dev_seen']['macro_f1']:.4f} "
                f"unseenF1={t['macro_f1']:.4f} AUROC={t['auroc']:.4f} "
                f"H_Acc={t['human_acc']:.4f} TPR1={t['tpr_at_1pct_fpr']:.4f} P={p:.4f}",
                flush=True,
            )
        best_seed, promoted = select_best_seed_by_dev(r_dir, seeds)
        print(
            f"{sid} SELECTED seed={best_seed} (devF1={promoted['dev_seen']['macro_f1']:.4f}, "
            f"unseenF1={promoted['test_unseen_mean']['macro_f1']:.4f})",
            flush=True,
        )


if __name__ == "__main__":
    main()
