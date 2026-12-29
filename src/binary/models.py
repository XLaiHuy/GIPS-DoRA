"""The eleven passage classifiers. All torch heads return one raw logit per row."""

import numpy as np
import torch
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC
from torch import nn
from torch.nn import functional as F

from src.models.dora import (
    GIPSAnchoredDoRALinear,
    GIPSDoRALinear,
    StandardDoRALinear,
    inject_gips_dora_into_backbone,
)

BACKBONES = {"phobert": "vinai/phobert-base-v2", "xlmr": "FacebookAI/xlm-roberta-large"}
TARGETS = ("query", "key", "value")
RANK = 16
RUNS = {
    "R01": (None, "svm"),
    "R02": (None, "cnn"),
    "R03": (None, "bilstm"),
    "R04": ("phobert", "full_ft"),
    "R05": ("phobert", "hybrid"),
    "R06": ("phobert", "dora"),
    "R07": ("xlmr", "dora"),
    "R08": ("phobert", "gips_dora"),
    "R09": ("xlmr", "gips_dora"),
    "R10": ("phobert", "random_fixed_dora"),
    "R11": ("xlmr", "random_fixed_dora"),
    "R12": ("phobert", "gips_dora_soft"),
    "R13": ("xlmr", "gips_dora_soft"),
    "R14": ("phobert", "hybrid_gips_soft"),
    "R15": ("xlmr", "hybrid_gips_soft"),
    "R16": ("phobert", "gips_pair_ft"),
    "R16a": ("phobert", "pair_only_ft"),
    "R16b": ("phobert", "gips_only_ft"),
}
FULL_FT_MODES = {"full_ft", "gips_pair_ft", "pair_only_ft", "gips_only_ft"}


def fit_lexical(train, *, svd=False, seed=42, components=256):
    if not train or any(r["split"] != "train" for r in train):
        raise ValueError("Fit requires train rows only")
    features = FeatureUnion(
        [
            ("word", TfidfVectorizer(ngram_range=(1, 2), lowercase=False, dtype=np.float32)),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb", ngram_range=(3, 5), lowercase=False, dtype=np.float32
                ),
            ),
        ]
    )
    estimator = (
        TruncatedSVD(n_components=components, random_state=seed)
        if svd
        else LinearSVC(class_weight="balanced", random_state=seed)
    )
    pipeline = Pipeline([("tfidf", features), ("svd" if svd else "svm", estimator)])
    return pipeline.fit([r["text"] for r in train], [r["label"] for r in train])


class PassageTextCNN(nn.Module):
    def __init__(self, vocab_size, embedding_dim=128, channels=128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.convs = nn.ModuleList(nn.Conv1d(embedding_dim, channels, k) for k in (2, 3, 4, 5))
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(4 * channels, 1))

    def forward(self, input_ids, attention_mask):
        x = self.embedding(input_ids).transpose(1, 2)
        x = F.pad(x, (0, max(0, 5 - x.size(-1))))
        lengths = attention_mask.sum(1, keepdim=True)
        pools = []
        for conv in self.convs:
            z = F.relu(conv(x))
            valid = (lengths - conv.kernel_size[0] + 1).clamp_min(1)
            padding = torch.arange(z.size(-1), device=z.device) >= valid
            pools.append(z.masked_fill(padding[:, None], 0).amax(-1))
        return self.head(torch.cat(pools, dim=1)).squeeze(-1)


def masked_mean(x, mask):
    return (x * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)


class PassageBiLSTM(nn.Module):
    def __init__(self, vocab_size, embedding_dim=128, hidden=128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embedding_dim, hidden, batch_first=True, num_layers=2, bidirectional=True, dropout=0.2
        )
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(4 * hidden, 1))

    def forward(self, input_ids, attention_mask):
        packed = nn.utils.rnn.pack_padded_sequence(
            self.embedding(input_ids),
            attention_mask.sum(1).cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        x, _ = nn.utils.rnn.pad_packed_sequence(
            self.lstm(packed)[0], batch_first=True, total_length=input_ids.size(1)
        )
        maximum = x.masked_fill(~attention_mask.bool().unsqueeze(-1), -torch.inf).amax(1)
        return self.head(torch.cat([masked_mean(x, attention_mask), maximum], dim=1)).squeeze(-1)


def _head(width):
    return nn.Sequential(nn.LayerNorm(width), nn.Dropout(0.1), nn.Linear(width, 1))


class HybridTFIDFPhoBERT(nn.Module):
    def __init__(self, encoder, feature_dim=256):
        super().__init__()
        self.encoder = encoder
        self.enc_norm = nn.LayerNorm(encoder.config.hidden_size)
        self.feat_norm = nn.LayerNorm(feature_dim)
        self.head = nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(encoder.config.hidden_size + feature_dim, 1),
        )

    def forward(self, input_ids, attention_mask, features):
        x = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        enc_vec = self.enc_norm(masked_mean(x, attention_mask))
        feat_vec = self.feat_norm(features)
        return self.head(torch.cat([enc_vec, feat_vec], dim=1)).squeeze(-1)


class HybridTFIDFPEFTDetector(nn.Module):
    def __init__(self, encoder, mode, q_gips_dict=None, feature_dim=256, seed=42):
        super().__init__()
        adapter_mode = "gips_dora_soft" if mode == "hybrid_gips_soft" else mode
        if adapter_mode not in {"dora", "gips_dora", "gips_dora_soft", "random_fixed_dora"}:
            raise ValueError(mode)
        self.encoder = encoder
        encoder.requires_grad_(False)
        keys = inject_gips_dora_into_backbone(
            encoder,
            a_gips=None,
            rank=RANK,
            num_layers=4,
            target_module_names=TARGETS,
            adapter_mode=adapter_mode,
            seed=seed,
            a_gips_by_module=q_gips_dict
            if adapter_mode in {"gips_dora", "gips_dora_soft"}
            else None,
        )
        if len(keys) != 12:
            raise ValueError(f"Expected 12 attention projections, found {keys}")
        self.adapters = {key: encoder.get_submodule("encoder." + key) for key in keys}
        self.enc_norm = nn.LayerNorm(encoder.config.hidden_size)
        self.feat_norm = nn.LayerNorm(feature_dim)
        self.head = nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(encoder.config.hidden_size + feature_dim, 1),
        )

    def forward(self, input_ids, attention_mask, features):
        x = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        enc_vec = self.enc_norm(masked_mean(x, attention_mask))
        feat_vec = self.feat_norm(features)
        return self.head(torch.cat([enc_vec, feat_vec], dim=1)).squeeze(-1)


class BinaryPEFTDetector(nn.Module):
    def __init__(self, encoder, mode, q_gips_dict=None, seed=42):
        super().__init__()
        self.encoder = encoder
        self.head = _head(encoder.config.hidden_size)
        if mode in FULL_FT_MODES:
            encoder.requires_grad_(True)
            return
        if mode not in {"dora", "gips_dora", "gips_dora_soft", "random_fixed_dora"}:
            raise ValueError(mode)
        encoder.requires_grad_(False)
        # Passing Q to the legacy random-fixed adapter would silently override its random basis.
        keys = inject_gips_dora_into_backbone(
            encoder,
            a_gips=None,
            rank=RANK,
            num_layers=4,
            target_module_names=TARGETS,
            adapter_mode=mode,
            seed=seed,
            a_gips_by_module=q_gips_dict if mode in {"gips_dora", "gips_dora_soft"} else None,
        )
        if len(keys) != 12:
            raise ValueError(f"Expected 12 attention projections, found {keys}")
        self.adapters = {key: encoder.get_submodule("encoder." + key) for key in keys}

    def forward(self, input_ids, attention_mask, return_repr=False):
        x = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        pooled = masked_mean(x, attention_mask)
        logits = self.head(pooled).squeeze(-1)
        return (logits, pooled) if return_repr else logits


def paired_counterfactual_margin_loss(logits_ai, logits_h, weights, margin=2.0):
    """Weighted softplus margin loss on paired (s_AI - s_H) from identical source passages."""
    per_pair = F.softplus(margin - (logits_ai.float() - logits_h.float()))
    w = weights.float()
    return (per_pair * w).sum() / w.sum().clamp_min(1e-6)


def gips_subspace_alignment_loss(repr_ai, repr_h, q_out, eps=1e-6):
    """Scale-invariant orthogonal energy penalty for paired Δh = h_AI - h_H against Q_out."""
    diff = repr_ai.float() - repr_h.float()
    q = q_out.to(device=diff.device, dtype=torch.float32)
    proj_energy = (diff @ q).square().sum(dim=-1)
    total_energy = diff.square().sum(dim=-1).clamp_min(eps)
    return (1.0 - proj_energy / total_energy).mean()


@torch.no_grad()
def compute_post_training_retention(model, q_gips_dict):
    """Mean ||(BA)Q||²_F / ||BA||²_F in percent, omitting zero-energy updates."""
    fractions = []
    for key, layer in model.adapters.items():
        if isinstance(layer, (StandardDoRALinear, GIPSAnchoredDoRALinear)):
            a = layer.A
        elif isinstance(layer, GIPSDoRALinear):
            a = layer.A_gips
        else:
            raise TypeError(key)
        q = q_gips_dict[key].to(layer.B)
        delta = layer.B @ a
        energy = delta.square().sum()
        if energy > 0:
            fractions.append(((delta @ q).square().sum() / energy).item())
    if not fractions:
        return None
    return round(100 * float(np.mean(fractions)), 3)
