"""Re-evaluate existing R01-R11 checkpoints with fair Dev-calibrated thresholding (no retraining)."""

import json
import shutil
import sys
from pathlib import Path

import joblib
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.binary import RESULTS
from src.binary.dataset import load_groups
from src.binary.encoding import encode, load_backbone
from src.binary.evaluator import evaluate
from src.binary.gips_extractor import cache_path
from src.binary.models import (
    RUNS,
    BinaryPEFTDetector,
    HybridTFIDFPEFTDetector,
    HybridTFIDFPhoBERT,
    PassageBiLSTM,
    PassageTextCNN,
    compute_post_training_retention,
)
from src.binary.training import _atomic_write_json, predict, select_best_seed_by_dev

BACKUP_FILES = (
    "MAIN_TABLE.md",
    "MAIN_TABLE.tex",
    "AI_BREAKDOWN_TABLE.md",
    "STABILITY_AND_SIGNIFICANCE.md",
    "seed_summary.json",
)
PRESERVE_KEYS = (
    "run_id",
    "mode",
    "backbone",
    "seed",
    "train_samples",
    "truncation_rate",
    "best_epoch",
    "patience",
    "anchor_lambda",
    "dev_macro_f1",
    "learning_rate",
    "trainable_parameters",
    "r_gips_retained",
)


def backup_existing_tables(root: Path) -> None:
    backup_dir = root / "backup_thresh0_tables"
    if backup_dir.exists():
        return
    present = [name for name in BACKUP_FILES if (root / name).is_file()]
    if not present:
        return
    backup_dir.mkdir(parents=True, exist_ok=True)
    for name in present:
        shutil.copy2(root / name, backup_dir / name)
    print(f"Backed up threshold=0.0 tables to {backup_dir}", flush=True)


def word_tokens_from_vocab(groups, vocab_path: Path):
    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    tokens = {
        k: [torch.tensor([vocab.get(w, 1) for w in r["text"].split()]) for r in rows]
        for k, rows in groups.items()
    }
    return tokens, len(vocab) + 2


def reeval_seed(run_id: str, seed_dir: Path, groups, device, batch_size: int, encoded_cache: dict):
    backbone, mode = RUNS[run_id]
    summary_path = seed_dir / "eval_summary.json"
    if not summary_path.is_file():
        return False
    prev = json.loads(summary_path.read_text(encoding="utf-8"))
    seed = int(prev["seed"])
    meta = {k: prev[k] for k in PRESERVE_KEYS if k in prev}

    if mode == "svm":
        lexical_path = seed_dir / "lexical.joblib"
        if not lexical_path.is_file():
            print(f"SKIP {run_id}: missing {lexical_path}", flush=True)
            return False
        lexical = joblib.load(lexical_path)
        scores = {
            k: lexical.decision_function([r["text"] for r in rows])
            for k, rows in groups.items()
            if k != "train"
        }
        np.save(seed_dir / "dev_scores.npy", np.asarray(scores["dev"], dtype=np.float32))
        np.save(seed_dir / "test_scores.npy", np.asarray(scores["test"], dtype=np.float32))
        updated = {**meta, **evaluate(groups, scores, calibrate_on_dev=True)}
        _atomic_write_json(summary_path, updated)
        print(
            f"{run_id} th={updated['decision_threshold']:+.3f} "
            f"devF1={updated['dev_seen']['macro_f1']:.4f} "
            f"unseenF1={updated['test_unseen_mean']['macro_f1']:.4f} "
            f"H_Acc={updated['test_unseen_mean']['human_acc']:.4f}",
            flush=True,
        )
        return True

    ckpt_path = seed_dir / "best.pt"
    if not ckpt_path.is_file():
        print(f"SKIP {run_id} seed={seed}: missing {ckpt_path}", flush=True)
        return False

    features = {}
    q = None
    if mode in ("hybrid", "hybrid_gips_soft"):
        lexical_path = seed_dir / "lexical.joblib"
        if not lexical_path.is_file():
            lexical_path = RESULTS / "lexical_cache" / f"svd_seed_{seed}.joblib"
        if not lexical_path.is_file():
            print(f"SKIP {run_id} seed={seed}: missing lexical SVD pipeline", flush=True)
            return False
        lexical = joblib.load(lexical_path)
        for k, rows in groups.items():
            if k == "train":
                continue
            x = lexical.transform([r["text"] for r in rows])
            features[k] = torch.from_numpy(np.pad(x, ((0, 0), (0, 256 - x.shape[1])))).float()
        del lexical

    if backbone is None:
        vocab_path = seed_dir / "vocab.json"
        if not vocab_path.is_file():
            print(f"SKIP {run_id} seed={seed}: missing {vocab_path}", flush=True)
            return False
        tokens, size = word_tokens_from_vocab(groups, vocab_path)
        pad = 0
        model = PassageTextCNN(size) if mode == "cnn" else PassageBiLSTM(size)
    else:
        if mode not in ("full_ft", "hybrid"):
            q = torch.load(cache_path(backbone), map_location="cpu", weights_only=True)
        if backbone not in encoded_cache:
            _, tokenizer = load_backbone(backbone)
            toks = {}
            for k, rows in groups.items():
                if k == "train":
                    continue
                toks[k], _ = encode(rows, backbone, tokenizer)
            encoded_cache[backbone] = (toks, tokenizer.pad_token_id)
        tokens, pad = encoded_cache[backbone]
        encoder, _ = load_backbone(backbone)
        if mode == "hybrid":
            model = HybridTFIDFPhoBERT(encoder)
        elif mode == "hybrid_gips_soft":
            model = HybridTFIDFPEFTDetector(encoder, mode, q, seed=seed)
        else:
            model = BinaryPEFTDetector(encoder, mode, q, seed)

    state = torch.load(ckpt_path, weights_only=True, map_location="cpu")
    model.load_state_dict(state, strict=False)
    model.to(device)
    datasets = {k: (v, features.get(k)) for k, v in tokens.items() if k != "train"}
    scores = {k: predict(model, ds, pad, device, batch_size) for k, ds in datasets.items()}
    np.save(seed_dir / "dev_scores.npy", np.asarray(scores["dev"], dtype=np.float32))
    np.save(seed_dir / "test_scores.npy", np.asarray(scores["test"], dtype=np.float32))
    retention = meta.get("r_gips_retained")
    if q is not None:
        retention = compute_post_training_retention(model, q)
    meta["r_gips_retained"] = retention
    updated = {**meta, **evaluate(groups, scores, retention, calibrate_on_dev=True)}
    _atomic_write_json(summary_path, updated)
    print(
        f"{run_id}/seed_{seed} th={updated['decision_threshold']:+.3f} "
        f"devF1={updated['dev_seen']['macro_f1']:.4f} "
        f"unseenF1={updated['test_unseen_mean']['macro_f1']:.4f} "
        f"H_Acc={updated['test_unseen_mean']['human_acc']:.4f}",
        flush=True,
    )
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return True


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--runs",
        nargs="+",
        choices=list(RUNS),
        default=[f"R{i:02d}" for i in range(1, 12)],
    )
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    backup_existing_tables(RESULTS)
    groups = load_groups()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Re-evaluating {args.runs} with Dev-calibrated threshold on {device}", flush=True)
    encoded_cache = {}
    for run_id in args.runs:
        run_dir = RESULTS / "runs" / run_id
        if not run_dir.is_dir():
            print(f"SKIP {run_id}: directory missing", flush=True)
            continue
        _, mode = RUNS[run_id]
        if mode == "svm":
            reeval_seed(run_id, run_dir, groups, device, args.batch_size, encoded_cache)
            continue
        seed_dirs = sorted(d for d in run_dir.glob("seed_*") if d.is_dir())
        found_seeds = []
        for sd in seed_dirs:
            try:
                s = int(sd.name.split("_", 1)[1])
            except ValueError:
                continue
            if reeval_seed(run_id, sd, groups, device, args.batch_size, encoded_cache):
                found_seeds.append(s)
        if found_seeds:
            best_seed, promoted = select_best_seed_by_dev(run_dir, found_seeds)
            print(
                f"{run_id} SELECTED seed={best_seed} th={promoted['decision_threshold']:+.3f} "
                f"(devF1={promoted['dev_seen']['macro_f1']:.4f}, "
                f"unseenF1={promoted['test_unseen_mean']['macro_f1']:.4f})",
                flush=True,
            )


if __name__ == "__main__":
    main()
