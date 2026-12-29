"""A1. Fit consensus directions on Train pairs, then probe frozen bases on Test."""

import argparse
import json
from collections import Counter

import numpy as np
import torch

from src.models.dora import locate_target_linear_modules
from src.models.gips import compute_consensus_subspace

from . import DATA, MAIN_AI, RESULTS
from .dataset import read_jsonl
from .encoding import autocast, encode, inputs, load_backbone
from .models import BACKBONES, RANK, TARGETS, masked_mean


def cache_path(name):
    return RESULTS / "gips_cache" / f"{name}_r{RANK}.pt"


def output_cache_path(name, tag="full"):
    return RESULTS / "gips_cache" / f"{name}_out_r{RANK}_{tag}.pt"


@torch.no_grad()
def extract_output_means(encoder, tokens, pad, device, batch_size):
    """Return [N, D] float32 masked-mean last hidden states on CPU."""
    encoder.eval()
    chunks = []
    for i in range(0, len(tokens), batch_size):
        batch = inputs(tokens[i : i + batch_size], pad, device)
        with autocast(device):
            h = encoder(**batch).last_hidden_state
        chunks.append(masked_mean(h.float(), batch["attention_mask"]).cpu())
    return torch.cat(chunks, dim=0)


def output_gips_basis_from_means(values, positions, names, rank=RANK):
    """Compute [D, rank] orthonormal consensus basis from paired hidden states."""
    diff = values[-len(positions) :].numpy() - values[positions].numpy()
    matrices = {str(n): diff[names == n] for n in np.unique(names)}
    q = compute_consensus_subspace(matrices, rank=rank, directional=True)
    return torch.from_numpy(q).float().contiguous()


def extract_output_gips_basis(encoder, train_rows, tokenizer, name, device, batch_size=32, rank=RANK):
    """Extract output-space Q_GIPS strictly from paired rows in train_rows."""
    rows, positions, names, _ = pairs(train_rows, "train")
    tokens, _ = encode(rows, name, tokenizer)
    encoder.to(device)
    values = extract_output_means(encoder, tokens, tokenizer.pad_token_id, device, batch_size)
    return output_gips_basis_from_means(values, positions, names, rank=rank)


@torch.no_grad()
def compute_repr_gips_retention(model, rows, tokens, pad, q_out, device, batch_size=32):
    """Measure % energy of Test (h_AI - h_H) lying inside span(Q_out)."""
    pid_to_idx = {r["passage_id"]: i for i, r in enumerate(rows)}
    rows_paired, positions, _, _ = pairs(rows, rows[0]["split"])
    paired_tokens = [tokens[pid_to_idx[r["passage_id"]]] for r in rows_paired]
    values = extract_output_means(model.encoder, paired_tokens, pad, device, batch_size)
    diff = values[-len(positions) :] - values[positions]
    q = q_out.detach().cpu().float()
    energy = (diff @ q).square().sum() / diff.square().sum().clamp_min(1e-12)
    return round(100.0 * float(energy.item()), 3)


def pairs(rows, split):
    human = {r["passage_id"]: r for r in rows if not r["label"]}
    paired = []
    missing = 0
    for row in rows:
        if row["split"] != split:
            raise ValueError(f"Non-{split} row in {split}")
        if row["label"]:
            if row["intervention_type"] not in MAIN_AI:
                raise ValueError("Unexpected tier for G0")
            source = human.get(row["source_passage_id"])
            if source is None:
                missing += 1  # A separately dropped Human source cannot form a pair.
                continue
            if row["document_id"] != source["document_id"]:
                raise ValueError("Mismatched pair documents")
            paired.append(row)
    ids = sorted({row["source_passage_id"] for row in paired})
    index = {pid: i for i, pid in enumerate(ids)}
    positions = [index[r["source_passage_id"]] for r in paired]
    names = np.array([r["model_name"] for r in paired])
    return [human[pid] for pid in ids] + paired, positions, names, missing


@torch.no_grad()
def extract_means(encoder, tokens, pad, device, batch_size):
    modules = locate_target_linear_modules(encoder, 4, TARGETS)
    if len(modules) != 12:
        raise ValueError(f"Expected 12 query/key/value modules, found {list(modules)}")
    means = {key: [] for key in modules}

    def capture(key):
        def hook(module, args):
            # In self-attention Q/K/V usually share the very same input.
            x = args[0]
            if x not in pooled:
                pooled[x] = masked_mean(x.float(), batch["attention_mask"]).cpu()
            means[key].append(pooled[x])

        return hook

    handles = [
        module.register_forward_pre_hook(capture(key)) for key, (_, _, module) in modules.items()
    ]
    try:
        encoder.eval()
        for i in range(0, len(tokens), batch_size):
            batch = inputs(tokens[i : i + batch_size], pad, device)
            pooled = {}
            with autocast(device):
                encoder(**batch)
    finally:
        for handle in handles:
            handle.remove()
    for key, chunks in means.items():
        if sum(len(c) for c in chunks) != len(tokens):
            raise ValueError(f"Missing or repeated hook at {key}")
    return means


def differences(means, positions, names):
    for key, chunks in means.items():
        values = torch.cat(chunks).numpy()
        diff = values[-len(positions) :] - values[positions]
        yield key, {str(n): diff[names == n] for n in np.unique(names)}


def probe(diff, basis):
    random = basis.shape[1] / basis.shape[0]
    energy = float(np.square(diff @ basis).sum(dtype=float) / np.square(diff).sum(dtype=float))
    return {"captured_energy": energy, "random_energy": random, "enrichment": energy / random}


def run(name, batch_size):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder, tokenizer = load_backbone(name)
    encoder.to(device)
    bases, report = {}, {"backbone": BACKBONES[name], "rank": RANK}
    for split in ("train", "test"):
        rows = list(read_jsonl(DATA / f"{split}.jsonl"))
        rows, positions, names, missing = pairs(rows, split)
        counts = Counter(names.tolist())
        if len(counts) != (5 if split == "train" else 9):
            raise ValueError(f"Unexpected generators for {split}: {counts}")
        documents = {r["document_id"] for r in rows}
        if split == "train":
            train_docs = documents
        elif documents & train_docs or counts.keys() & report["train"]["pairs"].keys():
            raise ValueError("Train/Test leakage in G0")
        tokens, rate = encode(rows, name, tokenizer)
        report[split] = {"pairs": counts, "missing_sources": missing, "truncation_rate": rate}
        print(name, split, report[split], flush=True)
        means = extract_means(encoder, tokens, tokenizer.pad_token_id, device, batch_size)
        if split == "train":
            for key, matrices in differences(means, positions, names):
                q = compute_consensus_subspace(matrices, rank=RANK, directional=True)
                bases[key] = torch.from_numpy(q).float().contiguous()
        else:
            modules = {}
            for key, matrices in differences(means, positions, names):
                modules[key] = {g: probe(x, bases[key].numpy()) for g, x in matrices.items()}
        del means
    report["modules"] = modules
    report["per_generator"] = {
        g: {
            metric: float(np.mean([m[g][metric] for m in modules.values()]))
            for metric in ("captured_energy", "random_energy", "enrichment")
        }
        for g in counts
    }
    report["mean_enrichment"] = float(
        np.mean([v["enrichment"] for v in report["per_generator"].values()])
    )
    path = cache_path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bases, path)
    (RESULTS / f"geometry_probe_{name}.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()
    for backbone in BACKBONES:
        if (
            args.skip_existing
            and cache_path(backbone).exists()
            and (RESULTS / f"geometry_probe_{backbone}.json").exists()
        ):
            continue
        run(backbone, args.batch_size)
