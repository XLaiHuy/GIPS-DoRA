"""Shared training, checkpoint selection, and final evaluation for the run matrix."""

import argparse
import json
import math
import random
from collections import Counter

import joblib
import numpy as np
import torch
from torch import nn

from src.models.dora import compute_gips_anchor_loss

from . import RESULTS
from .dataset import load_groups
from .encoding import autocast, encode, inputs, load_backbone
from .evaluator import dev_equal_macro_f1, evaluate, find_best_dev_threshold
from .gips_extractor import (
    cache_path,
    compute_repr_gips_retention,
    extract_output_gips_basis,
    output_cache_path,
)
from .models import (
    RUNS,
    BinaryPEFTDetector,
    HybridTFIDFPEFTDetector,
    HybridTFIDFPhoBERT,
    PassageBiLSTM,
    PassageTextCNN,
    compute_post_training_retention,
    fit_lexical,
    gips_subspace_alignment_loss,
    paired_counterfactual_margin_loss,
)

CORE = {"R05", "R06", "R07", "R08", "R09", "R12", "R13", "R14", "R15", "R16"}
PAIR_MODES = {"gips_pair_ft", "pair_only_ft", "gips_only_ft"}
ANCHOR_LAMBDA = 0.15
DEFAULT_PAIR_ALPHA = 0.5
DEFAULT_GIPS_LAMBDA = 0.25
DEFAULT_PAIR_MARGIN = 2.0


def build_train_pair_index(train_rows, *, paraphrase_weight=2.0, generated_weight=1.0):
    """Build (ai_idx, human_idx, weight) pairs strictly inside train_rows with matching doc_id."""
    human_idx = {r["passage_id"]: i for i, r in enumerate(train_rows) if not r["label"]}
    index = []
    for ai_i, r in enumerate(train_rows):
        if not r["label"]:
            continue
        h_i = human_idx.get(r.get("source_passage_id"))
        if h_i is None:
            continue
        if train_rows[h_i]["document_id"] != r["document_id"]:
            raise ValueError("Mismatched document_id in counterfactual pair")
        tier = r.get("intervention_type")
        w = paraphrase_weight if tier in ("p_heavy", "p_medium") else generated_weight
        index.append((ai_i, h_i, float(w)))
    return index


def sample_train(rows, limit, seed):
    if limit is None or limit >= len(rows):
        return rows
    if limit < 2:
        raise ValueError("Need at least two training samples")
    rng = random.Random(seed)
    human = [r for r in rows if not r["label"]]
    ai = [r for r in rows if r["label"]]
    n = max(1, min(limit - 1, round(limit * len(ai) / len(rows))))
    return rng.sample(human, limit - n) + rng.sample(ai, n)


def batches(tokens, features, pad, device, batch_size, shuffle=False):
    order = torch.randperm(len(tokens)).tolist() if shuffle else range(len(tokens))
    for start in range(0, len(tokens), batch_size):
        idx = list(order[start : start + batch_size])
        batch = inputs([tokens[i] for i in idx], pad, device)
        if features is not None:
            batch["features"] = features[idx].to(device)
        yield idx, batch


@torch.no_grad()
def predict(model, dataset, pad, device, batch_size):
    model.eval()
    outputs = []
    with autocast(device):
        for _, batch in batches(*dataset, pad, device, batch_size):
            outputs.append(model(**batch).float().cpu())
    return torch.cat(outputs).numpy()


def train_neural(
    model,
    datasets,
    groups,
    pad,
    path,
    args,
    lr,
    *,
    patience=2,
    anchor_lambda=0.0,
    pair_index=None,
    q_out=None,
    pair_alpha=0.0,
    gips_lambda=0.0,
    pair_margin=DEFAULT_PAIR_MARGIN,
    pair_batch_size=8,
):
    from transformers import get_cosine_schedule_with_warmup

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    labels = torch.tensor([r["label"] for r in groups["train"]], device=device, dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=(1 - labels).sum() / labels.sum())
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr)
    steps = math.ceil(len(labels) / args.batch_size) * args.epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(0.1 * steps), steps)
    use_pairs = (pair_alpha > 0 or gips_lambda > 0) and bool(pair_index)
    q_out_dev = q_out.to(device=device, dtype=torch.float32) if q_out is not None else None
    train_tokens = datasets["train"][0]
    best, best_epoch = -1.0, 0
    history = []
    checkpoint = path / "best.pt"
    for epoch in range(1, args.epochs + 1):
        model.train()
        pair_order = torch.randperm(len(pair_index)).tolist() if use_pairs else None
        p_cursor = 0
        for idx, batch in batches(*datasets["train"], pad, device, args.batch_size, shuffle=True):
            optimizer.zero_grad(set_to_none=True)
            with autocast(device):
                loss = loss_fn(model(**batch), labels[idx])
                if anchor_lambda > 0:
                    loss = loss + anchor_lambda * compute_gips_anchor_loss(model)
                if use_pairs:
                    n_p = min(pair_batch_size, len(pair_index))
                    cur = [
                        pair_index[pair_order[(p_cursor + j) % len(pair_index)]]
                        for j in range(n_p)
                    ]
                    p_cursor += n_p
                    h_toks = [train_tokens[h] for _, h, _ in cur]
                    a_toks = [train_tokens[a] for a, _, _ in cur]
                    w_t = torch.tensor([w for _, _, w in cur], device=device, dtype=torch.float32)
                    pair_batch = inputs(h_toks + a_toks, pad, device)
                    p_logits, p_repr = model(**pair_batch, return_repr=True)
                    logits_h, logits_ai = p_logits[:n_p], p_logits[n_p:]
                    repr_h, repr_ai = p_repr[:n_p], p_repr[n_p:]
                    if pair_alpha > 0:
                        loss = loss + pair_alpha * paired_counterfactual_margin_loss(
                            logits_ai, logits_h, w_t, margin=pair_margin
                        )
                    if gips_lambda > 0 and q_out_dev is not None:
                        loss = loss + gips_lambda * gips_subspace_alignment_loss(
                            repr_ai, repr_h, q_out_dev
                        )
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
        dev = predict(model, datasets["dev"], pad, device, args.batch_size)
        thresh = find_best_dev_threshold(groups["dev"], dev)
        score = dev_equal_macro_f1(groups["dev"], dev, threshold=thresh)
        print(
            f"{path.parent.name}/{path.name} epoch {epoch} "
            f"dev_seen.equal_macro_f1={score:.5f} (th={thresh:+.3f})",
            flush=True,
        )
        history.append(score)
        if score > best:
            best, best_epoch = score, epoch
            torch.save(
                {k: p.detach().cpu() for k, p in model.named_parameters() if p.requires_grad},
                checkpoint,
            )
        elif epoch - best_epoch >= patience:
            break
    model.load_state_dict(
        torch.load(checkpoint, weights_only=True, map_location="cpu"), strict=False
    )
    scores = {
        k: predict(model, ds, pad, device, args.batch_size)
        for k, ds in datasets.items()
        if k != "train"
    }
    return scores, {
        "best_epoch": best_epoch,
        "patience": patience,
        "anchor_lambda": float(anchor_lambda),
        "pair_alpha": float(pair_alpha),
        "gips_lambda": float(gips_lambda),
        "pair_margin": float(pair_margin),
        "dev_macro_f1": history,
        "learning_rate": lr,
        "trainable_parameters": sum(p.numel() for p in params),
    }


def word_inputs(groups, path):
    counts = Counter(w for r in groups["train"] for w in r["text"].split())
    vocab = {w: i for i, w in enumerate(counts, 2)}  # zero padding, one unknown
    (path / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    tokens = {
        k: [torch.tensor([vocab.get(w, 1) for w in r["text"].split()]) for r in rows]
        for k, rows in groups.items()
    }
    return tokens, len(vocab) + 2


def run(run_id, groups, path, args, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    backbone, mode = RUNS[run_id]
    train = groups["train"]
    path.mkdir(exist_ok=True, parents=True)
    print(f"{run_id} {mode} seed={seed} train={len(train)}", flush=True)
    info = {
        "run_id": run_id,
        "mode": mode,
        "backbone": backbone,
        "seed": seed,
        "train_samples": len(train),
    }
    features, retention, q = {}, None, None
    if mode in ("svm", "hybrid", "hybrid_gips_soft"):
        if mode == "svm":
            lexical = fit_lexical(train, svd=False, seed=seed)
            joblib.dump(lexical, path / "lexical.joblib")
            scores = {
                k: lexical.decision_function([r["text"] for r in rows])
                for k, rows in groups.items()
                if k != "train"
            }
            np.save(path / "dev_scores.npy", np.asarray(scores["dev"], dtype=np.float32))
            np.save(path / "test_scores.npy", np.asarray(scores["test"], dtype=np.float32))
            return {**info, **evaluate(groups, scores, calibrate_on_dev=True)}
        cache_dir = (
            RESULTS / "lexical_cache"
            if args.max_train_samples is None
            else RESULTS / "smoke" / str(args.max_train_samples) / "lexical_cache"
        )
        cache_dir.mkdir(exist_ok=True, parents=True)
        svd_cache = cache_dir / f"svd_seed_{seed}.joblib"
        if svd_cache.is_file():
            print(f"Loading cached SVD pipeline: {svd_cache}", flush=True)
            lexical = joblib.load(svd_cache)
        else:
            lexical = fit_lexical(train, svd=True, seed=seed)
            tmp_svd = svd_cache.with_suffix(".tmp.joblib")
            joblib.dump(lexical, tmp_svd)
            tmp_svd.replace(svd_cache)
        if mode == "hybrid":
            joblib.dump(lexical, path / "lexical.joblib")
        for k, rows in groups.items():
            x = lexical.transform([r["text"] for r in rows])
            # Small smoke samples can have fewer singular vectors than 256.
            features[k] = torch.from_numpy(np.pad(x, ((0, 0), (0, 256 - x.shape[1])))).float()
        del lexical

    anchor_lambda = 0.0
    pair_index, q_out, pair_alpha, gips_lambda = None, None, 0.0, 0.0
    pair_margin = getattr(args, "pair_margin", DEFAULT_PAIR_MARGIN)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if backbone is None:
        tokens, size = word_inputs(groups, path)
        pad = 0
        model = PassageTextCNN(size) if mode == "cnn" else PassageBiLSTM(size)
        lr = 1e-3
        patience = 3
    else:
        if mode not in ("full_ft", "hybrid") and mode not in PAIR_MODES:
            q = torch.load(cache_path(backbone), map_location="cpu", weights_only=True)
        encoder, tokenizer = load_backbone(backbone)
        pad = tokenizer.pad_token_id
        if mode in PAIR_MODES:
            if args.max_train_samples is None:
                out_cache = output_cache_path(backbone, tag="full")
                if out_cache.is_file():
                    q_out = torch.load(out_cache, map_location="cpu", weights_only=True)
                else:
                    print(f"Extracting output-space Q_GIPS -> {out_cache}", flush=True)
                    q_out = extract_output_gips_basis(
                        encoder, train, tokenizer, backbone, device, batch_size=32
                    )
                    out_cache.parent.mkdir(parents=True, exist_ok=True)
                    tmp_out = out_cache.with_suffix(".tmp.pt")
                    torch.save(q_out, tmp_out)
                    tmp_out.replace(out_cache)
            else:
                q_out = extract_output_gips_basis(
                    encoder, train, tokenizer, backbone, device, batch_size=32
                )
            pair_index = build_train_pair_index(train)
            if not pair_index:
                raise ValueError(f"{run_id} ({mode}) found zero counterfactual pairs in train")
            pair_alpha = (
                getattr(args, "pair_alpha", DEFAULT_PAIR_ALPHA)
                if mode in ("gips_pair_ft", "pair_only_ft")
                else 0.0
            )
            gips_lambda = (
                getattr(args, "gips_lambda", DEFAULT_GIPS_LAMBDA)
                if mode in ("gips_pair_ft", "gips_only_ft")
                else 0.0
            )
            print(
                f"{run_id} pairs={len(pair_index)} pair_alpha={pair_alpha} "
                f"gips_lambda={gips_lambda} margin={pair_margin}",
                flush=True,
            )
        tokens, rates = {}, {}
        for k, rows in groups.items():
            tokens[k], rates[k] = encode(rows, backbone, tokenizer)
        info["truncation_rate"] = rates
        print(backbone, "truncation_rate", rates, flush=True)
        if mode == "hybrid":
            model = HybridTFIDFPhoBERT(encoder)
        elif mode == "hybrid_gips_soft":
            model = HybridTFIDFPEFTDetector(encoder, mode, q, seed=seed)
        else:
            model = BinaryPEFTDetector(encoder, mode, q, seed)
        lr = 2e-5 if q is None else 2e-4
        patience = 2
        anchor_lambda = ANCHOR_LAMBDA if mode in ("gips_dora_soft", "hybrid_gips_soft") else 0.0
    datasets = {k: (v, features.get(k)) for k, v in tokens.items()}
    # DoRA initialization consumes more random draws than the fixed-A controls.
    # Align shuffles and dropout across paired runs after initializing the weights.
    torch.manual_seed(seed)
    scores, history = train_neural(
        model,
        datasets,
        groups,
        pad,
        path,
        args,
        lr,
        patience=patience,
        anchor_lambda=anchor_lambda,
        pair_index=pair_index,
        q_out=q_out,
        pair_alpha=pair_alpha,
        gips_lambda=gips_lambda,
        pair_margin=pair_margin,
    )
    np.save(path / "dev_scores.npy", np.asarray(scores["dev"], dtype=np.float32))
    np.save(path / "test_scores.npy", np.asarray(scores["test"], dtype=np.float32))
    if q is not None:
        retention = compute_post_training_retention(model, q)
    result = {**info, **history, **evaluate(groups, scores, retention, calibrate_on_dev=True)}
    if q_out is not None:
        result["r_gips_repr_retained"] = compute_repr_gips_retention(
            model, groups["test"], tokens["test"], pad, q_out, device, batch_size=32
        )
    return result


def _atomic_write_json(path, payload):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def select_best_seed_by_dev(run_dir, candidate_seeds):
    """Promote the winning seed strictly by highest dev_seen.macro_f1 (lowest seed tie-break)."""
    candidates = []
    for seed in sorted(set(int(s) for s in candidate_seeds)):
        summary_path = run_dir / f"seed_{seed}" / "eval_summary.json"
        if summary_path.is_file():
            data = json.loads(summary_path.read_text(encoding="utf-8"))
            candidates.append((data["dev_seen"]["macro_f1"], -seed, seed, data, summary_path.parent))
    if not candidates:
        raise FileNotFoundError(f"No seed summaries found under {run_dir}")
    candidates.sort(reverse=True)
    _, _, best_seed, best_data, best_dir = candidates[0]
    promoted = dict(best_data)
    promoted["selected_by"] = "best_dev_seen_macro_f1"
    promoted["all_seeds"] = sorted(c[2] for c in candidates)
    _atomic_write_json(run_dir / "eval_summary.json", promoted)
    for name in ("dev_scores.npy", "test_scores.npy"):
        scores_src = best_dir / name
        if scores_src.is_file():
            tmp_scores = run_dir / f"{scores_src.stem}.tmp.npy"
            tmp_scores.write_bytes(scores_src.read_bytes())
            tmp_scores.replace(run_dir / name)
    return best_seed, promoted


def main(transformers):
    runs = [k for k, (backbone, _) in RUNS.items() if bool(backbone) == transformers]
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", choices=runs, default=runs)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seeds", help="Comma-separated seeds. Applies to all neural runs (R02-R15).")
    parser.add_argument("--max-train-samples", type=int)
    parser.add_argument("--epochs", type=int, default=5 if transformers else 12)
    parser.add_argument("--batch-size", type=int, default=16 if transformers else 64)
    parser.add_argument("--pair-alpha", type=float, default=DEFAULT_PAIR_ALPHA)
    parser.add_argument("--gips-lambda", type=float, default=DEFAULT_GIPS_LAMBDA)
    parser.add_argument("--pair-margin", type=float, default=DEFAULT_PAIR_MARGIN)
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1:
        parser.error("Epochs and batch size must be positive")
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()] if args.seeds else [args.seed]
    root = RESULTS / "runs"
    if args.max_train_samples is not None:
        root = RESULTS / "smoke" / str(args.max_train_samples) / "runs"
    groups = load_groups()
    for run_id in args.runs:
        run_dir = root / run_id
        run_dir.mkdir(exist_ok=True, parents=True)
        _, mode = RUNS[run_id]
        run_seeds = seeds[:1] if mode == "svm" else seeds
        for seed in run_seeds:
            seed_dir = run_dir if mode == "svm" else (run_dir / f"seed_{seed}")
            summary = seed_dir / "eval_summary.json"
            if args.skip_existing and summary.exists():
                existing = json.loads(summary.read_text(encoding="utf-8"))
                if existing.get("seed") == seed:
                    print(f"Skipping {run_id} seed={seed}")
                    continue
            train = sample_train(groups["train"], args.max_train_samples, seed)
            result = run(run_id, dict(groups, train=train), seed_dir, args, seed)
            _atomic_write_json(summary, result)
            print(run_id, f"seed={seed}", result["test_unseen_mean"], flush=True)
        if mode != "svm":
            best_seed, promoted = select_best_seed_by_dev(run_dir, run_seeds)
            print(
                f"{run_id} SELECTED seed={best_seed} (dev_seen F1={promoted['dev_seen']['macro_f1']:.4f}, "
                f"unseen F1={promoted['test_unseen_mean']['macro_f1']:.4f})",
                flush=True,
            )
