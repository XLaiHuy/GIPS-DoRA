"""Analytical Fast-DetectGPT curvature and Log-Likelihood zero-shot detectors."""

from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F

from .encoding import autocast
from .qwen_teacher import qwen_inputs


def compute_fast_detect_scores_from_logits(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute analytical Fast-DetectGPT conditional curvature and mean log-likelihood.

    Returns (curvature, mean_logprob), each float32 ndarray of shape (batch_size,).
    Higher scores indicate text closer to the model's expected high-probability choices (more AI-like).
    """
    shift_logits = logits[:, :-1, :].float()
    targets = input_ids[:, 1:].long()
    mask = (attention_mask[:, 1:].bool() & attention_mask[:, :-1].bool()).float()

    log_probs = F.log_softmax(shift_logits, dim=-1)
    probs = log_probs.exp()
    obs = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)

    mu = (probs * log_probs).sum(dim=-1)
    var = (probs * (log_probs - mu.unsqueeze(-1)).square()).sum(dim=-1).clamp_min(0.0)

    denom_std = (var * mask).sum(dim=-1).clamp_min(eps).sqrt()
    curvature = ((obs - mu) * mask).sum(dim=-1) / denom_std
    mean_logprob = (obs * mask).sum(dim=-1) / mask.sum(dim=-1).clamp_min(1.0)
    return (
        curvature.detach().cpu().numpy().astype(np.float32),
        mean_logprob.detach().cpu().numpy().astype(np.float32),
    )


@torch.no_grad()
def score_fast_detect_gpt(
    model: torch.nn.Module,
    tokens: list[torch.Tensor],
    pad_id: int,
    device: torch.device,
    batch_size: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Score tokenized passages with causal LM in a single batched forward pass."""
    model.eval()
    curvs: list[np.ndarray] = []
    lps: list[np.ndarray] = []
    with autocast(device):
        for start in range(0, len(tokens), batch_size):
            batch = qwen_inputs(tokens[start : start + batch_size], pad_id, device)
            out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
            c, lp = compute_fast_detect_scores_from_logits(
                out.logits, batch["input_ids"], batch["attention_mask"]
            )
            curvs.append(c)
            lps.append(lp)
    return np.concatenate(curvs), np.concatenate(lps)
