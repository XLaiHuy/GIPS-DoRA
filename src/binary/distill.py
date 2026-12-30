"""Counterfactual-Aware PEFT Knowledge Distillation (CA-PEFT-KD) for PhoBERT-v2."""

import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.counterfactual.aligner import segment_sentences
from src.models.dora import inject_gips_dora_into_backbone

from .encoding import autocast, inputs
from .evaluator import dev_equal_macro_f1, find_best_dev_threshold
from .models import RANK, TARGETS, _head, masked_mean
from .training import batches, predict

DEFAULT_KD_TEMP = 2.0
DEFAULT_KD_BETA = 0.5
DEFAULT_PAIR_GAMMA = 0.5


def binary_kl_distill_loss(student_logits, teacher_logits, temperature: float = DEFAULT_KD_TEMP):
    """Temperature-scaled Bernoulli KL(sigma(s_T/T) || sigma(s_S/T)) * T^2 (>= 0, autocast-safe)."""
    t = float(temperature)
    s_scaled = student_logits.float() / t
    t_scaled = teacher_logits.float() / t
    p_t = torch.sigmoid(t_scaled)
    ce = F.binary_cross_entropy_with_logits(s_scaled, p_t, reduction="mean")
    ent = F.binary_cross_entropy_with_logits(t_scaled, p_t, reduction="mean")
    return (ce - ent).clamp_min(0.0) * (t * t)


def paired_delta_kd_loss(
    s_ai,
    s_h,
    t_ai,
    t_h,
    weights,
    temperature: float = DEFAULT_KD_TEMP,
):
    """Weighted SmoothL1 on topic-cancelled logit shifts (s_AI - s_H)/T vs (t_AI - t_H)/T."""
    t = float(temperature)
    ds = (s_ai.float() - s_h.float()) / t
    dt = (t_ai.float() - t_h.float()) / t
    per_pair = F.smooth_l1_loss(ds, dt, reduction="none")
    w = weights.float()
    return (per_pair * w).sum() / w.sum().clamp_min(1e-6)


class AllLayerDoRAPhoBERT(nn.Module):
    """PhoBERT-v2 with DoRA applied across ALL transformer layers (PEFT-at-both-ends ablation)."""

    def __init__(self, encoder: nn.Module, *, rank: int = RANK, seed: int = 42):
        super().__init__()
        self.encoder = encoder
        self.head = _head(encoder.config.hidden_size)
        encoder.requires_grad_(False)
        n_layers = int(encoder.config.num_hidden_layers)
        keys = inject_gips_dora_into_backbone(
            encoder,
            a_gips=None,
            rank=rank,
            num_layers=n_layers,
            target_module_names=TARGETS,
            adapter_mode="dora",
            seed=seed,
        )
        expected = len(TARGETS) * n_layers
        if len(keys) != expected:
            raise ValueError(f"Expected {expected} PhoBERT attention projections, found {len(keys)}")
        self.adapters = {key: encoder.get_submodule("encoder." + key) for key in keys}

    def forward(self, input_ids, attention_mask):
        x = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        return self.head(masked_mean(x, attention_mask)).squeeze(-1)


def truncate_to_first_n_sentences(text: str, n: int = 2) -> str:
    sents = segment_sentences(text)
    if len(sents) <= n:
        return text
    return " ".join(sents[:n])


def truncate_row_for_short_eval(row: dict, n: int = 2) -> dict:
    """Return a shallow copy truncated to the first n complete sentences for both text & text_wseg."""
    short_text = truncate_to_first_n_sentences(row["text"], n=n)
    out = dict(row)
    out["text"] = short_text
    out["word_count"] = len(short_text.split())
    if "text_wseg" in row and row["text_wseg"]:
        try:
            from .text_preprocess import word_segment

            out["text_wseg"] = word_segment(short_text)
        except Exception:
            out["text_wseg"] = truncate_to_first_n_sentences(row["text_wseg"], n=n)
    return out


def train_distill(
    model: nn.Module,
    datasets: dict,
    groups: dict,
    pad: int,
    path: Path,
    args,
    lr: float,
    teacher_train_logits: np.ndarray | torch.Tensor,
    *,
    patience: int = 2,
    temperature: float = DEFAULT_KD_TEMP,
    kd_beta: float = DEFAULT_KD_BETA,
    pair_gamma: float = DEFAULT_PAIR_GAMMA,
    pair_index=None,
    pair_batch_size: int = 8,
    device: torch.device | None = None,
):
    from transformers import get_cosine_schedule_with_warmup

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    path.mkdir(parents=True, exist_ok=True)
    labels = torch.tensor([r["label"] for r in groups["train"]], device=device, dtype=torch.float32)
    t_logits = torch.as_tensor(teacher_train_logits, device=device, dtype=torch.float32)
    if t_logits.shape != labels.shape:
        raise ValueError(f"teacher_train_logits shape {tuple(t_logits.shape)} != train {tuple(labels.shape)}")

    loss_fn = nn.BCEWithLogitsLoss(pos_weight=(1 - labels).sum() / labels.sum())
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr)
    steps = math.ceil(len(labels) / args.batch_size) * args.epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, max(1, int(0.1 * steps)), steps)

    use_pairs = pair_gamma > 0 and bool(pair_index)
    train_tokens = datasets["train"][0]
    train_features = datasets["train"][1]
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
                s_out = model(**batch)
                loss = loss_fn(s_out, labels[idx])
                if kd_beta > 0:
                    loss = loss + kd_beta * binary_kl_distill_loss(
                        s_out, t_logits[idx], temperature=temperature
                    )
                if use_pairs:
                    n_p = min(pair_batch_size, len(pair_index))
                    cur = [
                        pair_index[pair_order[(p_cursor + j) % len(pair_index)]]
                        for j in range(n_p)
                    ]
                    p_cursor += n_p
                    h_idx = [h for _, h, _ in cur]
                    a_idx = [a for a, _, _ in cur]
                    w_t = torch.tensor([w for _, _, w in cur], device=device, dtype=torch.float32)
                    pair_batch = inputs(
                        [train_tokens[h] for h in h_idx] + [train_tokens[a] for a in a_idx],
                        pad,
                        device,
                    )
                    if train_features is not None:
                        pair_batch["features"] = train_features[h_idx + a_idx].to(device)
                    p_logits = model(**pair_batch)
                    loss = loss + pair_gamma * paired_delta_kd_loss(
                        p_logits[n_p:],
                        p_logits[:n_p],
                        t_logits[a_idx],
                        t_logits[h_idx],
                        w_t,
                        temperature=temperature,
                    )
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
        dev = predict(model, datasets["dev"], pad, device, args.batch_size)
        th = find_best_dev_threshold(groups["dev"], dev)
        score = dev_equal_macro_f1(groups["dev"], dev, threshold=th)
        print(
            f"{path.parent.name}/{path.name} epoch {epoch} "
            f"dev_seen.equal_macro_f1={score:.5f} (th={th:+.3f})",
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
        "temperature": float(temperature),
        "kd_beta": float(kd_beta),
        "pair_gamma": float(pair_gamma),
        "dev_macro_f1": history,
        "learning_rate": lr,
        "trainable_parameters": sum(p.numel() for p in params),
    }
