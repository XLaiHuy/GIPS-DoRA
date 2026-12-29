"""Gap 2 verification: Low-Diversity 2-Seen -> 9-Unseen OOD suite across 3 balanced LLM pairs."""

import argparse
import json
import random
import sys
from pathlib import Path

import joblib
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.binary import OOD, RESULTS, STRESS
from src.binary.dataset import load_groups
from src.binary.encoding import encode, load_backbone
from src.binary.evaluator import evaluate
from src.binary.gips_extractor import (
    compute_repr_gips_retention,
    extract_output_gips_basis,
    output_cache_path,
)
from src.binary.models import BinaryPEFTDetector, fit_lexical
from src.binary.training import (
    DEFAULT_GIPS_LAMBDA,
    DEFAULT_PAIR_ALPHA,
    DEFAULT_PAIR_MARGIN,
    _atomic_write_json,
    build_train_pair_index,
    train_neural,
)

FOLDS = {
    "fold1_deepseek_llama": (
        "deepseek-ai/DeepSeek-V4.1-Flash",
        "meta-llama/Llama-3.3-70B-Instruct",
    ),
    "fold2_glm_gpt": (
        "THUDM/glm-4-9b-chat",
        "gpt-6-luna",
    ),
    "fold3_llama_phi": (
        "meta-llama/Llama-3.3-70B-Instruct",
        "microsoft/phi-4",
    ),
}
MODELS = ("svm", "phobert_ft", "gips_pair_phobert")


def filter_fold_groups(groups, allowed_gens):
    allowed = set(allowed_gens)
    test_gens = {r["model_name"] for r in groups["test"] if r["label"]}
    if allowed & test_gens:
        raise ValueError(f"Fold generator overlap with Test: {allowed & test_gens}")
    train = [r for r in groups["train"] if not r["label"] or r["model_name"] in allowed]
    dev = [r for r in groups["dev"] if not r["label"] or r["model_name"] in allowed]
    train_docs = {r["document_id"] for r in train}
    dev_docs = {r["document_id"] for r in dev}
    test_docs = {r["document_id"] for r in groups["test"]}
    if (train_docs & dev_docs) or (train_docs & test_docs) or (dev_docs & test_docs):
        raise ValueError("Document leakage detected across splits")
    return {
        "train": train,
        "dev": dev,
        "test": groups["test"],
        STRESS: groups[STRESS],
        OOD: groups[OOD],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", nargs="+", choices=list(FOLDS), default=list(FOLDS))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--pair-alpha", type=float, default=DEFAULT_PAIR_ALPHA)
    parser.add_argument("--gips-lambda", type=float, default=DEFAULT_GIPS_LAMBDA)
    parser.add_argument("--pair-margin", type=float, default=DEFAULT_PAIR_MARGIN)
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    out_root = RESULTS / "low_diversity_2seen"
    groups = load_groups()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for fold_name in args.folds:
        fold_gens = FOLDS[fold_name]
        fold_groups = filter_fold_groups(groups, fold_gens)
        fold_train = fold_groups["train"]
        train_ai = sum(1 for r in fold_train if r["label"])
        pair_index = build_train_pair_index(fold_train)
        print(
            f"\n=== FOLD {fold_name} gens={fold_gens} "
            f"train={len(fold_train)} (AI={train_ai}, pairs={len(pair_index)}) ===",
            flush=True,
        )

        # Pre-check whether any neural model needs running
        need_neural = any(
            not (args.skip_existing and (out_root / fold_name / m / "eval_summary.json").is_file())
            for m in ("phobert_ft", "gips_pair_phobert")
        )
        tokens = None
        tokenizer = None
        pad = None
        q_out = None
        if need_neural:
            encoder_tmp, tokenizer = load_backbone("phobert")
            pad = tokenizer.pad_token_id
            q_cache = output_cache_path("phobert", tag=fold_name)
            if q_cache.is_file():
                q_out = torch.load(q_cache, map_location="cpu", weights_only=True)
            else:
                print(f"Extracting fold Q_out -> {q_cache}", flush=True)
                q_out = extract_output_gips_basis(
                    encoder_tmp, fold_train, tokenizer, "phobert", device, batch_size=32
                )
                q_cache.parent.mkdir(parents=True, exist_ok=True)
                tmp_q = q_cache.with_suffix(".tmp.pt")
                torch.save(q_out, tmp_q)
                tmp_q.replace(q_cache)
            del encoder_tmp
            if device.type == "cuda":
                torch.cuda.empty_cache()
            tokens = {}
            for k, rows in fold_groups.items():
                tokens[k], _ = encode(rows, "phobert", tokenizer)

        for model_name in MODELS:
            m_dir = out_root / fold_name / model_name
            summary_path = m_dir / "eval_summary.json"
            if args.skip_existing and summary_path.is_file():
                print(f"Skipping {fold_name}/{model_name}", flush=True)
                continue
            m_dir.mkdir(parents=True, exist_ok=True)
            torch.manual_seed(args.seed)
            np.random.seed(args.seed)
            random.seed(args.seed)

            meta = {
                "fold": fold_name,
                "seen_generators": list(fold_gens),
                "model": model_name,
                "seed": args.seed,
                "train_samples": len(fold_train),
                "train_ai_samples": train_ai,
                "train_pairs": len(pair_index),
            }
            if model_name == "svm":
                lexical = fit_lexical(fold_train, svd=False, seed=args.seed)
                joblib.dump(lexical, m_dir / "lexical.joblib")
                scores = {
                    k: lexical.decision_function([r["text"] for r in rows])
                    for k, rows in fold_groups.items()
                    if k != "train"
                }
                np.save(m_dir / "dev_scores.npy", np.asarray(scores["dev"], dtype=np.float32))
                np.save(m_dir / "test_scores.npy", np.asarray(scores["test"], dtype=np.float32))
                result = {**meta, **evaluate(fold_groups, scores, calibrate_on_dev=True)}
                _atomic_write_json(summary_path, result)
            else:
                encoder, _ = load_backbone("phobert")
                mode = "full_ft" if model_name == "phobert_ft" else "gips_pair_ft"
                model = BinaryPEFTDetector(encoder, mode, None, args.seed)
                datasets = {k: (v, None) for k, v in tokens.items()}
                torch.manual_seed(args.seed)
                if mode == "full_ft":
                    scores, history = train_neural(
                        model, datasets, fold_groups, pad, m_dir, args, lr=2e-5, patience=2
                    )
                else:
                    scores, history = train_neural(
                        model,
                        datasets,
                        fold_groups,
                        pad,
                        m_dir,
                        args,
                        lr=2e-5,
                        patience=2,
                        pair_index=pair_index,
                        q_out=q_out,
                        pair_alpha=args.pair_alpha,
                        gips_lambda=args.gips_lambda,
                        pair_margin=args.pair_margin,
                    )
                np.save(m_dir / "dev_scores.npy", np.asarray(scores["dev"], dtype=np.float32))
                np.save(m_dir / "test_scores.npy", np.asarray(scores["test"], dtype=np.float32))
                repr_ret = compute_repr_gips_retention(
                    model, fold_groups["test"], tokens["test"], pad, q_out, device, batch_size=32
                )
                result = {
                    **meta,
                    **history,
                    **evaluate(fold_groups, scores, calibrate_on_dev=True),
                    "r_gips_repr_retained": repr_ret,
                }
                _atomic_write_json(summary_path, result)
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            t = result["test_unseen_mean"]
            p_rec = (result.get("ai_breakdown") or {}).get("ai_paraphrased_recall", 0.0)
            print(
                f"DONE {fold_name}/{model_name}: "
                f"devF1={result['dev_seen']['macro_f1']:.4f} "
                f"unseenF1={t['macro_f1']:.4f} AUROC={t['auroc']:.4f} "
                f"TPR1={t['tpr_at_1pct_fpr']:.4f} P={p_rec:.4f} "
                f"R_repr={result.get('r_gips_repr_retained', '--')}",
                flush=True,
            )


if __name__ == "__main__":
    main()
