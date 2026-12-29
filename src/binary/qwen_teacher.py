"""Qwen2.5-3B Teacher detector: Frozen+Linear (T0), LoRA (T1), and DoRA (T2)."""

import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from src.models.dora import inject_gips_dora_into_backbone

from .encoding import autocast
from .evaluator import dev_equal_macro_f1, evaluate, find_best_dev_threshold
from .models import masked_mean

QWEN_MODEL_ID = "Qwen/Qwen2.5-3B"
QWEN_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")
QWEN_PEFT_LAYERS = 8
QWEN_RANK = 16
QWEN_MAX_LEN = 256
VALID_QWEN_MODES = ("frozen_linear", "lora", "dora")


def load_qwen_backbone(model_id: str = QWEN_MODEL_ID):
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    try:
        encoder = AutoModel.from_pretrained(model_id, dtype=dtype, use_cache=False)
    except TypeError:
        encoder = AutoModel.from_pretrained(model_id, torch_dtype=dtype, use_cache=False)
    return encoder, tokenizer


def encode_qwen(rows, tokenizer, max_length: int = QWEN_MAX_LEN):
    tokens = []
    truncated = 0
    for start in range(0, len(rows), 512):
        batch = [r["text"] for r in rows[start : start + 512]]
        seqs = tokenizer(batch, truncation=False, verbose=False)["input_ids"]
        for ids in seqs:
            if not ids:
                ids = [tokenizer.eos_token_id]
            if len(ids) > max_length:
                ids = ids[:max_length]
                truncated += 1
            tokens.append(torch.tensor(ids, dtype=torch.long))
    return tokens, truncated / max(len(rows), 1)


def qwen_inputs(tokens, pad_id: int, device: torch.device):
    ids = pad_sequence(tokens, batch_first=True, padding_value=pad_id).to(device)
    return {"input_ids": ids, "attention_mask": ids.ne(pad_id).long()}


class QwenBinaryDetector(nn.Module):
    def __init__(
        self,
        encoder: nn.Module,
        mode: str,
        *,
        num_layers: int = QWEN_PEFT_LAYERS,
        rank: int = QWEN_RANK,
        seed: int = 42,
        grad_checkpointing: bool = True,
    ):
        super().__init__()
        if mode not in VALID_QWEN_MODES:
            raise ValueError(f"Unsupported Qwen mode {mode!r}; expected {VALID_QWEN_MODES}")
        self.encoder = encoder
        self.mode = mode
        encoder.requires_grad_(False)
        self.injected_keys = []
        if mode in ("lora", "dora"):
            keys = inject_gips_dora_into_backbone(
                encoder,
                a_gips=None,
                rank=rank,
                num_layers=num_layers,
                target_module_names=QWEN_TARGETS,
                adapter_mode=mode,
                seed=seed,
            )
            expected = len(QWEN_TARGETS) * num_layers
            if len(keys) != expected:
                raise ValueError(f"Expected {expected} Qwen attention projections, found {len(keys)}")
            self.injected_keys = keys
            if grad_checkpointing:
                if hasattr(encoder, "enable_input_require_grads"):
                    encoder.enable_input_require_grads()
                if hasattr(encoder, "gradient_checkpointing_enable"):
                    encoder.gradient_checkpointing_enable(
                        gradient_checkpointing_kwargs={"use_reentrant": False}
                    )
        hidden = encoder.config.hidden_size
        self.head = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Dropout(0.1),
            nn.Linear(hidden, 1),
        ).float()

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = masked_mean(out.last_hidden_state.float(), attention_mask)
        return self.head(pooled).squeeze(-1)


def _iter_qwen_batches(tokens, pad_id, device, batch_size, shuffle=False):
    order = torch.randperm(len(tokens)).tolist() if shuffle else range(len(tokens))
    for start in range(0, len(tokens), batch_size):
        idx = list(order[start : start + batch_size])
        yield idx, qwen_inputs([tokens[i] for i in idx], pad_id, device)


@torch.no_grad()
def predict_qwen(model, tokens, pad_id, device, batch_size=32):
    model.eval()
    outputs = []
    with autocast(device):
        for _, batch in _iter_qwen_batches(tokens, pad_id, device, batch_size, shuffle=False):
            outputs.append(model(**batch).float().cpu())
    return torch.cat(outputs).numpy()


@torch.no_grad()
def extract_teacher_train_logits(model, train_tokens, pad_id, device, batch_size=32):
    """Export raw float32 logits strictly on Train for offline CA-PEFT-KD."""
    return predict_qwen(model, train_tokens, pad_id, device, batch_size=batch_size).astype(np.float32)


def train_qwen_teacher(
    model: QwenBinaryDetector,
    tokens: dict,
    groups: dict,
    pad_id: int,
    out_dir: Path,
    *,
    epochs: int = 3,
    batch_size: int = 8,
    grad_accum: int = 2,
    lr: float = 2e-4,
    patience: int = 2,
    device: torch.device | None = None,
    eval_batch_size: int = 32,
):
    from transformers import get_cosine_schedule_with_warmup

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    out_dir.mkdir(parents=True, exist_ok=True)
    labels = torch.tensor([r["label"] for r in groups["train"]], device=device, dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=(1 - labels).sum() / labels.sum())
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr)
    micro_steps = math.ceil(len(labels) / batch_size)
    total_opt_steps = math.ceil(micro_steps / grad_accum) * epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, max(1, int(0.1 * total_opt_steps)), total_opt_steps
    )
    best, best_epoch = -1.0, 0
    history = []
    ckpt_path = out_dir / "best.pt"
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        for step_i, (idx, batch) in enumerate(
            _iter_qwen_batches(tokens["train"], pad_id, device, batch_size, shuffle=True),
            start=1,
        ):
            with autocast(device):
                loss = loss_fn(model(**batch), labels[idx]) / grad_accum
            loss.backward()
            if (step_i % grad_accum == 0) or (step_i == micro_steps):
                nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
        dev = predict_qwen(model, tokens["dev"], pad_id, device, batch_size=eval_batch_size)
        th = find_best_dev_threshold(groups["dev"], dev)
        score = dev_equal_macro_f1(groups["dev"], dev, threshold=th)
        print(
            f"{out_dir.parent.name}/{out_dir.name} epoch {epoch} "
            f"dev_seen.equal_macro_f1={score:.5f} (th={th:+.3f})",
            flush=True,
        )
        history.append(score)
        if score > best:
            best, best_epoch = score, epoch
            torch.save(
                {k: p.detach().cpu() for k, p in model.named_parameters() if p.requires_grad},
                ckpt_path,
            )
        elif epoch - best_epoch >= patience:
            break
    model.load_state_dict(
        torch.load(ckpt_path, weights_only=True, map_location="cpu"), strict=False
    )
    scores = {
        k: predict_qwen(model, toks, pad_id, device, batch_size=eval_batch_size)
        for k, toks in tokens.items()
        if k != "train"
    }
    np.save(out_dir / "dev_scores.npy", np.asarray(scores["dev"], dtype=np.float32))
    np.save(out_dir / "test_scores.npy", np.asarray(scores["test"], dtype=np.float32))
    metrics = evaluate(groups, scores, calibrate_on_dev=True)
    return {
        "best_epoch": best_epoch,
        "patience": patience,
        "dev_macro_f1": history,
        "learning_rate": lr,
        "trainable_parameters": sum(p.numel() for p in params),
        **metrics,
    }
