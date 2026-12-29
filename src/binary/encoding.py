"""Shared single-passage encoding for G0 and the training suite."""

import torch
from torch.nn.utils.rnn import pad_sequence

from .models import BACKBONES

MAX_LENGTH = 256


def load_backbone(name):
    from transformers import AutoModel, AutoTokenizer

    source = BACKBONES[name]
    tokenizer = AutoTokenizer.from_pretrained(source, use_fast=name != "phobert")
    encoder = AutoModel.from_pretrained(source, add_pooling_layer=False)
    expected = 12 if name == "phobert" else 24
    if encoder.config.num_hidden_layers != expected:
        raise ValueError(f"Expected {expected} layers for {source}")
    return encoder, tokenizer


def encode(rows, name, tokenizer):
    field = "text_wseg" if name == "phobert" else "text"
    tokens = []
    truncated = 0
    for start in range(0, len(rows), 512):
        batch = [r[field] for r in rows[start : start + 512]]
        # Count true overflows before clipping. Both backbones end with a single SEP.
        sequences = tokenizer(batch, truncation=False, verbose=False)["input_ids"]
        for ids in sequences:
            if len(ids) > MAX_LENGTH:
                ids = ids[: MAX_LENGTH - 1] + ids[-1:]
                truncated += 1
            tokens.append(torch.tensor(ids, dtype=torch.long))
    return tokens, truncated / len(rows)


def inputs(tokens, pad, device):
    ids = pad_sequence(tokens, batch_first=True, padding_value=pad).to(device)
    return {"input_ids": ids, "attention_mask": ids.ne(pad).long()}


def autocast(device):
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda")
