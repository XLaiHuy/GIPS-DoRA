"""CPU-only checks. No pretrained weights or external API calls are required."""

import gzip
import json
import unicodedata
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

from src.binary import DATA, OOD, SPLITS, STRESS
from src.binary.dataset import read_jsonl, validate
from src.binary.encoding import encode
from src.binary.evaluator import (
    dev_equal_macro_f1,
    document_cluster_bootstrap,
    evaluate,
    find_best_dev_threshold,
)
from src.binary.distill import (
    AllLayerDoRAPhoBERT,
    binary_kl_distill_loss,
    paired_delta_kd_loss,
    train_distill,
    truncate_row_for_short_eval,
    truncate_to_first_n_sentences,
)
from src.binary.qwen_teacher import QwenBinaryDetector
from src.binary.training import build_train_pair_index, select_best_seed_by_dev, train_neural
from src.binary.gips_extractor import (
    differences,
    extract_means,
    output_gips_basis_from_means,
    pairs,
    probe,
)
from src.binary.models import (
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
from src.binary.text_preprocess import MAX_WORDS, indicators, preprocess, word_segment
from src.models.dora import (
    GIPSAnchoredDoRALinear,
    GIPSDoRALinear,
    StandardDoRALinear,
    compute_gips_anchor_loss,
)


@pytest.fixture(scope="module", autouse=True)
def small_cpu_batches():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def test_symmetric_nfc_markdown_and_wseg():
    raw = "\ufeff## **oneM2M**\r\nđược\t“nghiên cứu”\u00a0—\u200b‘thử’ – và\rnhằm\nmục tiêu"
    p = preprocess(unicodedata.normalize("NFD", raw))
    assert p.text == """oneM2M được "nghiên cứu" - 'thử' - và nhằm mục tiêu."""
    assert "terminal_period" in p.events
    assert p.text_wseg == word_segment(p.text) and "_" in p.text_wseg
    assert not any(indicators(p.text).values())


def test_meta_and_corruption():
    for prefix in (
        "Sure,",
        "Here is the rewrite:",
        "Dưới đây là đoạn văn:",
        "Dưới đây là phiên bản đã sửa:",
    ):
        assert preprocess(prefix + " Nội dung.").text == "Nội dung."
    academic = "Dưới đây là bảng số liệu. Tuy nhiên, kết quả khác."
    assert preprocess(academic).text == academic
    for bad in ("", "汉字", "Tiếng Ж", "Thử \ufffd", "Dưới đây là bảng <|im_end|>"):
        assert not preprocess(bad).text


def test_citations_ellipsis_and_spacing():
    raw = (
        "Kết quả : chính,Vì vậy;được!Tốt?Đúng [1] [1, 2] [16,tr.48] [2-5] [3; p.4] ."
        "Đây là [x]... mà vẫn, ... tốt…Điều này http://a.vn www.a.vn a@b.net ..."
    )
    assert preprocess(raw).text == (
        "Kết quả: chính, Vì vậy; được! Tốt? Đúng. Đây là [x] mà vẫn, tốt. Điều này."
    )
    protected = (
        "3.14 v2.0 TP.HCM TS.An PGS.TS.Bình ThS.C KS.D CN.E VD.F v.v.G Stt.A A.B a.py b.json c.net"
    )
    assert preprocess(protected + " (mẫu)").text == protected + " (mẫu)."
    assert preprocess("Tài liệu (https://example.org). Ví dụ, ….").text == "Tài liệu. Ví dụ."


def test_prompt_domain_leadin_cleaning():
    p1 = preprocess(
        "Trong lĩnh vực Khoa học máy tính và Công nghệ Thông tin, "
        "giao thức mới hoạt động tốt. Câu hai."
    )
    assert p1.text == "Giao thức mới hoạt động tốt. Câu hai."
    assert "prompt_domain_leadin" in p1.events
    assert not indicators(p1.text)["prompt_domain_leadin"]

    p2 = preprocess(
        "Trong chuyên ngành Khoa học máy tính và Công nghệ Thông tin, "
        "oneM2M là chuẩn mở. Câu hai."
    )
    assert p2.text == "oneM2M là chuẩn mở. Câu hai."
    assert "prompt_domain_leadin" in p2.events

    p3 = preprocess("Trong bối cảnh chuyển đổi số, hệ thống hoạt động ổn định. Câu hai.")
    assert p3.text == "Trong bối cảnh chuyển đổi số, hệ thống hoạt động ổn định. Câu hai."
    assert "prompt_domain_leadin" not in p3.events


def test_sentence_boundary():
    first = "Đầu " + "từ " * 102 + "cuối."
    p = preprocess(f"{first} {first} Câu thừa.")
    assert p.text == f"{first} {first}" and p.sentence_count == 2
    assert len(p.text.split()) == MAX_WORDS and "length_trim" in p.events
    dropped = preprocess(first + " " + "Rất " * 110 + "dài.")
    assert not dropped.text and "fewer_than_two_fit" in dropped.events


def test_jsonl_magic(tmp_path):
    for filename, payload in [
        ("a.jsonl", gzip.compress(b'{"key":1}')),
        ("b.jsonl.gz", b'{"key":1}'),
    ]:
        path = tmp_path / filename
        path.write_bytes(payload)
        assert list(read_jsonl(path)) == [{"key": 1}]


@pytest.mark.skipif(not (DATA / "dataset_stats.json").exists(), reason="Build dataset first")
def test_dataset_and_ledger():
    stats = json.loads((DATA / "dataset_stats.json").read_text(encoding="utf-8"))
    groups = {s: list(read_jsonl(DATA / f"{s}.jsonl")) for s in (*SPLITS, OOD, STRESS)}
    validate(groups)
    ledger = list(read_jsonl(DATA / "cleaning_ledger.jsonl"))
    exceptions = {r["passage_id"] for r in ledger if "short_sentence_exception" in r["events"]}
    expected = dict(zip((*SPLITS, STRESS, OOD), (17677, 4893, 11681, 3917, 624)))
    for key, rows in groups.items():
        assert stats["before"]["splits"][key]["total"] == expected[key]
        assert stats["after"]["splits"][key]["total"] == len(rows)
        for r in rows:
            assert r["text"] and r["text_wseg"] and "_" not in r["text"]
            assert r["sentence_count"] >= 2 or r["passage_id"] in exceptions
            assert r["word_count"] == len(r["text"].split()) <= MAX_WORDS
            assert unicodedata.is_normalized("NFC", r["text"])
            assert not set("“”‘’—–\r\n").intersection(r["text"])
            assert (r["intervention_type"] == "p_light") == (key == STRESS)
    assert sum(map(len, groups.values())) + sum(r["dropped"] for r in ledger) == sum(
        expected.values()
    )
    test = groups["test"]
    assert stats["before"]["test_length_auroc"] == pytest.approx(0.6236, abs=0.00005)
    assert stats["after"]["test_length_auroc"] == pytest.approx(
        roc_auc_score([r["label"] for r in test], [r["word_count"] for r in test])
    )
    assert stats["after"]["artifacts"]["prompt_domain_leadin"] == 0
    dropped_p_light = [r for r in ledger if r["reason"] == "p_light_identical_to_human"]
    assert len(dropped_p_light) > 0
    dropped_test_p_light = sum(1 for r in dropped_p_light if r["split"] == "test")
    human_canon = {
        r["passage_id"]: " ".join(unicodedata.normalize("NFC", r["text"]).split()).casefold()
        for sp in SPLITS
        for r in groups[sp]
        if not r["label"]
    }
    for row in groups[STRESS]:
        src = human_canon.get(row["source_passage_id"])
        assert src is None or " ".join(unicodedata.normalize("NFC", row["text"]).split()).casefold() != src
    assert stats["after"]["splits"][STRESS]["per_split"]["test"] == 1788 - dropped_test_p_light
    assert stats["after"]["splits"][OOD]["docs"] == 9
    for key in ("dev", "test", OOD):
        original = groups[key][0]["document_id"]
        groups[key][0]["document_id"] = groups["train"][0]["document_id"]
        with pytest.raises(ValueError, match="Document overlap"):
            validate(groups)
        groups[key][0]["document_id"] = original
    ai = next(r for r in test if r["label"])
    original = ai["intervention_type"]
    ai["intervention_type"] = "p_light"
    with pytest.raises(ValueError, match="Misplaced record"):
        validate(groups)
    ai["intervention_type"] = original
    ai["model_name"] = next(r["model_name"] for r in groups["train"] if r["label"])
    with pytest.raises(ValueError, match="Generator overlap"):
        validate(groups)


def test_fit_train_only():
    rows = [
        {
            "split": "train",
            "text": f"Train sample {i} " + ("yes" if i % 2 else "no"),
            "label": i % 2,
        }
        for i in range(10)
    ]
    dev = {"split": "dev", "text": "secretTerm", "label": 0}
    for use_svd in (True, False):
        with pytest.raises(ValueError, match="train"):
            fit_lexical(rows + [dev], svd=use_svd)
        pipeline = fit_lexical(rows, svd=use_svd, components=4)
        if use_svd:
            assert pipeline.transform([dev["text"]]).shape == (1, 4)
        else:
            assert pipeline.decision_function([dev["text"]]).shape == (1,)
        word = pipeline["tfidf"].transformer_list[0][1]
        assert "Train" in word.vocabulary_ and dev["text"] not in word.vocabulary_


class TinyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=32)
        self.emb = nn.Embedding(64, 32)
        self.encoder = nn.Module()
        self.encoder.layer = nn.ModuleList(
            [
                nn.ModuleDict({k: nn.Linear(32, 32) for k in ("query", "key", "value")})
                for _ in range(5)
            ]
        )

    def forward(self, input_ids, attention_mask):
        x = self.emb(input_ids)
        for layer in self.encoder.layer:
            x = x + sum(proj(x) for proj in layer.values()) / 3
        return SimpleNamespace(last_hidden_state=x)


def backward(model, **kwargs):
    ids = torch.tensor([[1, 2, 3, 0, 0], [4, 5, 6, 7, 8]])
    logits = model(ids, ids.ne(0).long(), **kwargs)
    assert logits.shape == (2,) and torch.isfinite(logits).all()
    nn.functional.binary_cross_entropy_with_logits(logits, torch.tensor([0.0, 1.0])).backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in model.parameters()
        if p.requires_grad
    )


def test_scratch_and_full_ft():
    backward(PassageTextCNN(64))
    backward(PassageBiLSTM(64))
    hybrid = HybridTFIDFPhoBERT(TinyEncoder())
    assert isinstance(hybrid.enc_norm, nn.LayerNorm) and isinstance(hybrid.feat_norm, nn.LayerNorm)
    backward(hybrid, features=torch.randn(2, 256))
    backward(BinaryPEFTDetector(TinyEncoder(), "full_ft"))


def test_peft_controls():
    # Generate synthetic Q independently of the random-fixed adapter's seed.
    torch.manual_seed(123)
    q = {
        f"layer.{i}.{key}": torch.linalg.qr(torch.randn(32, 16)).Q
        for i in range(1, 5)
        for key in ("query", "key", "value")
    }
    counts = {}
    for mode in ("dora", "gips_dora", "random_fixed_dora"):
        model = BinaryPEFTDetector(TinyEncoder(), mode, q)
        assert set(model.adapters) == set(q)
        backward(model)
        counts[mode] = 0
        for key, layer in model.adapters.items():
            assert layer.B.requires_grad and layer.magnitude.requires_grad
            counts[mode] += layer.B.numel()
            if mode == "dora":
                assert isinstance(layer, StandardDoRALinear) and layer.A.requires_grad
                counts[mode] += layer.A.numel()
            else:
                assert isinstance(layer, GIPSDoRALinear) and not layer.A_gips.requires_grad
                assert torch.equal(layer.A_gips, q[key].T) == (mode == "gips_dora")
        torch.optim.SGD(model.parameters(), lr=0.1).step()
        retained = compute_post_training_retention(model, q)
        if mode == "gips_dora":
            assert retained == 100.0
        else:
            assert 0 < retained < 90
    assert counts["dora"] == 2 * counts["gips_dora"] == 2 * counts["random_fixed_dora"]


def test_hook_pairs_and_probe():
    base = {"split": "train", "document_id": "d", "passage_id": "h", "label": 0}
    ai = dict(
        base,
        passage_id="a",
        source_passage_id="h",
        label=1,
        model_name="seen",
        intervention_type="p_medium",
    )
    with pytest.raises(ValueError):
        pairs([base, dict(ai, split="test")], "train")
    _, positions, names, missing = pairs([base, ai], "train")
    assert not missing
    encoder = TinyEncoder()
    means = extract_means(
        encoder, [torch.tensor([2, 3]), torch.tensor([1])], 0, torch.device("cpu"), 2
    )
    assert len(means) == 12
    assert all(not m._forward_pre_hooks for m in encoder.modules())
    for _, groups in differences(means, positions, names):
        assert groups["seen"].shape == (1, 32)
    assert probe(np.eye(4)[:2], np.eye(4)[:, :2])["enrichment"] == 2


def test_backbone_fields_and_truncation():
    rows = [{"text": "canonical", "text_wseg": "word_segmented"}]
    for name, expected in [("phobert", "word_segmented"), ("xlmr", "canonical")]:

        def tokenizer(batch, expected=expected, **kwargs):
            assert batch == [expected]
            return {"input_ids": [list(range(260))]}

        tokens, rate = encode(rows, name, tokenizer)
        assert rate == 1 and len(tokens[0]) == 256 and tokens[0][-1] == 259


def test_equal_generator_weight_and_test_only_stress():
    human, a, b = ({"label": int(bool(name)), "model_name": name} for name in (None, "a", "b"))
    groups = {
        "dev": [human, a],
        "test": [human, a, a, b],
        STRESS: [{"split": "train"}, {"split": "test"}],
        OOD: [human],
    }
    scores = {"dev": [-1, 1], "test": [-1, 1, 1, -1], STRESS: [-1, 1], OOD: [-1]}
    result = evaluate(groups, scores)
    assert result["test_unseen_mean"]["accuracy"] == 0.75
    assert result["test_unseen_mean"]["tpr_at_5pct_fpr"] == 0.5
    assert result["ai_breakdown"] == {}
    assert result["stress_test_p_light"] == {"count": 1, "ai_recall": 1}
    assert result["non_cs_ood"]["human_acc"] == 1


def test_ai_breakdown_recall():
    human = {"label": 0, "model_name": None, "intervention_type": "human"}
    g = {"label": 1, "model_name": "a", "intervention_type": "g_independent"}
    ph = {"label": 1, "model_name": "a", "intervention_type": "p_heavy"}
    pm = {"label": 1, "model_name": "b", "intervention_type": "p_medium"}
    groups = {
        "dev": [human, g],
        "test": [human, g, ph, pm],
        STRESS: [{"split": "test"}],
        OOD: [human],
    }
    scores = {"dev": [-1, 1], "test": [-1, 1, 1, -1], STRESS: [1], OOD: [-1]}
    bd = evaluate(groups, scores)["ai_breakdown"]
    assert bd["ai_generated_recall"] == 1.0
    assert bd["ai_paraphrased_recall"] == 0.5
    assert bd["per_tier_ai_recall"] == {
        "g_independent": {"count": 1, "ai_recall": 1.0},
        "p_heavy": {"count": 1, "ai_recall": 1.0},
        "p_medium": {"count": 1, "ai_recall": 0.0},
    }


def test_equal_dev_seen_and_bootstrap_and_best_dev_seed(tmp_path):
    human = {"label": 0, "model_name": None}
    gen_a = {"label": 1, "model_name": "a"}
    gen_b = {"label": 1, "model_name": "b"}
    dev_rows = [human, gen_a, gen_a, gen_a, gen_b]
    dev_scores = [-1, 1, 1, 1, -1]
    res = evaluate(
        {"dev": dev_rows, "test": [human, gen_a, gen_b], STRESS: [{"split": "test"}], OOD: [human]},
        {"dev": dev_scores, "test": [-1, 1, 1], STRESS: [1], OOD: [-1]},
    )
    assert res["dev_seen"]["macro_f1"] == pytest.approx(dev_equal_macro_f1(dev_rows, dev_scores))
    assert res["dev_seen"]["macro_f1"] != pytest.approx(res["dev_seen_pooled"]["macro_f1"])

    docs = ["d1", "d1", "d2", "d2", "d3", "d3", "d4", "d4"]
    labels = [0, 1, 0, 1, 0, 1, 0, 1]
    models = [None, "a", None, "a", None, "b", None, "b"]
    sa = np.array([-1, 1, -1, 1, -1, 1, -1, 1], dtype=np.float32)
    sb = np.array([-1, -1, -1, -1, -1, 1, -1, 1], dtype=np.float32)
    boot = document_cluster_bootstrap(docs, labels, models, sa, sb, n_resamples=200, seed=7)
    assert boot["n_clusters"] == 4 and boot["delta_observed"] > 0
    assert boot["ci_95"][0] <= boot["delta_mean"] <= boot["ci_95"][1]
    assert 0.0 <= boot["p_value"] <= 1.0

    # Verify best-Dev selector NEVER peeks at Test
    for seed, dev_f1, test_f1 in ((42, 0.80, 0.99), (43, 0.91, 0.85), (44, 0.91, 0.90)):
        sd = tmp_path / f"seed_{seed}"
        sd.mkdir()
        (sd / "eval_summary.json").write_text(
            json.dumps(
                {
                    "seed": seed,
                    "dev_seen": {"macro_f1": dev_f1},
                    "test_unseen_mean": {"macro_f1": test_f1},
                }
            ),
            encoding="utf-8",
        )
        np.save(sd / "dev_scores.npy", np.array([float(seed) + 0.5], dtype=np.float32))
        np.save(sd / "test_scores.npy", np.array([float(seed)], dtype=np.float32))
    best_seed, promoted = select_best_seed_by_dev(tmp_path, [42, 43, 44])
    assert best_seed == 43  # tied with 44 on Dev, lowest seed wins; 42 ignored despite higher Test
    assert promoted["selected_by"] == "best_dev_seen_macro_f1"
    assert promoted["all_seeds"] == [42, 43, 44]
    assert float(np.load(tmp_path / "dev_scores.npy")[0]) == 43.5
    assert float(np.load(tmp_path / "test_scores.npy")[0]) == 43.0


def test_soft_gips_and_hybrid_peft():
    assert RUNS["R12"] == ("phobert", "gips_dora_soft")
    assert RUNS["R13"] == ("xlmr", "gips_dora_soft")
    assert RUNS["R14"] == ("phobert", "hybrid_gips_soft")
    assert RUNS["R15"] == ("xlmr", "hybrid_gips_soft")

    torch.manual_seed(321)
    q = {
        f"layer.{i}.{key}": torch.linalg.qr(torch.randn(32, 16)).Q
        for i in range(1, 5)
        for key in ("query", "key", "value")
    }
    for cls, mode, extra in (
        (BinaryPEFTDetector, "gips_dora_soft", {}),
        (HybridTFIDFPEFTDetector, "hybrid_gips_soft", {"features": torch.randn(2, 256)}),
    ):
        model = cls(TinyEncoder(), mode, q, seed=42)
        assert set(model.adapters) == set(q)
        for layer in model.adapters.values():
            assert isinstance(layer, GIPSAnchoredDoRALinear)
            assert layer.A.requires_grad and layer.B.requires_grad and layer.magnitude.requires_grad
            assert not layer.Q_gips.requires_grad
        # Initial anchor loss is ~0 because A starts inside span(Q_gips)
        init_loss = compute_gips_anchor_loss(model)
        assert torch.isfinite(init_loss) and init_loss.item() == pytest.approx(0.0, abs=1e-6)
        ids = torch.tensor([[1, 2, 3, 0, 0], [4, 5, 6, 7, 8]])
        logits = model(ids, ids.ne(0).long(), **extra)
        loss = nn.functional.binary_cross_entropy_with_logits(
            logits, torch.tensor([0.0, 1.0])
        ) + 0.15 * compute_gips_anchor_loss(model)
        loss.backward()
        assert all(
            p.grad is not None and torch.isfinite(p.grad).all()
            for p in model.parameters()
            if p.requires_grad
        )
        # Apply synthetic update and check retention and anchor loss
        with torch.no_grad():
            for layer in model.adapters.values():
                layer.B.add_(0.05)
        assert compute_post_training_retention(model, q) == pytest.approx(100.0, abs=1e-2)
        with torch.no_grad():
            for layer in model.adapters.values():
                layer.A.add_(0.1 * torch.randn_like(layer.A))
        drifted_loss = compute_gips_anchor_loss(model)
        assert drifted_loss.item() > 0.0
        retained = compute_post_training_retention(model, q)
        assert 0.0 < retained <= 100.0


def test_dev_threshold_calibration_and_bootstrap_thresholds():
    # Logits heavily shifted by +5.0: fixed threshold 0.0 predicts all AI (terrible H_Acc).
    human = {"label": 0, "model_name": None}
    gen_a = {"label": 1, "model_name": "a"}
    gen_b = {"label": 1, "model_name": "b"}
    dev_rows = [human] * 20 + [gen_a] * 10 + [gen_b] * 10
    dev_scores = np.array([3.5 + 0.05 * i for i in range(20)] + [6.0 + 0.05 * i for i in range(20)])
    test_rows = [human] * 10 + [gen_a] * 5 + [gen_b] * 5
    test_scores = np.array([3.6 + 0.05 * i for i in range(10)] + [6.1 + 0.05 * i for i in range(10)])
    groups = {
        "dev": dev_rows,
        "test": test_rows,
        STRESS: [{"split": "test"}],
        OOD: [human],
    }
    scores = {
        "dev": dev_scores,
        "test": test_scores,
        STRESS: np.array([6.5]),
        OOD: np.array([3.8]),
    }
    uncal = evaluate(groups, scores, calibrate_on_dev=False)
    cal = evaluate(groups, scores, calibrate_on_dev=True)
    assert uncal["decision_threshold"] == 0.0
    assert uncal["test_unseen_mean"]["human_acc"] == 0.0
    assert 4.4 < cal["decision_threshold"] < 6.05
    assert cal["test_unseen_mean"]["macro_f1"] == 1.0
    assert cal["test_unseen_mean"]["human_acc"] == 1.0
    assert cal["non_cs_ood"]["human_acc"] == 1.0
    assert cal["stress_test_p_light"]["ai_recall"] == 1.0
    th = find_best_dev_threshold(dev_rows, dev_scores)
    assert th == cal["decision_threshold"]

    docs = ["d1", "d1", "d2", "d2", "d3", "d3", "d4", "d4"]
    labels = [0, 1, 0, 1, 0, 1, 0, 1]
    models = [None, "a", None, "a", None, "b", None, "b"]
    sa = np.array([4.0, 6.0, 4.0, 6.0, 4.0, 6.0, 4.0, 6.0], dtype=np.float32)
    sb = np.array([-1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0], dtype=np.float32)
    boot = document_cluster_bootstrap(
        docs, labels, models, sa, sb, threshold_a=5.0, threshold_b=0.0, n_resamples=200, seed=7
    )
    assert boot["delta_observed"] == pytest.approx(0.0)


def test_gips_pair_losses_index_and_smoke_train(tmp_path):
    assert RUNS["R16"] == ("phobert", "gips_pair_ft")
    assert RUNS["R16a"] == ("phobert", "pair_only_ft")
    assert RUNS["R16b"] == ("phobert", "gips_only_ft")

    # 1. Paired counterfactual margin loss: monotonicity & w_P=2.0 weighting
    l_ai = torch.tensor([0.0, 0.0], requires_grad=True)
    l_h = torch.tensor([0.0, 0.0], requires_grad=True)
    w = torch.tensor([1.0, 2.0])
    loss_low = paired_counterfactual_margin_loss(l_ai, l_h, w, margin=2.0)
    loss_low.backward()
    assert torch.isfinite(l_ai.grad).all() and torch.isfinite(l_h.grad).all()
    assert abs(l_ai.grad[1].item()) == pytest.approx(2.0 * abs(l_ai.grad[0].item()), rel=1e-5)
    loss_high = paired_counterfactual_margin_loss(
        torch.tensor([3.0, 3.0]), torch.tensor([-1.0, -1.0]), w, margin=2.0
    )
    assert loss_high.item() < loss_low.item()

    # 2. GIPS subspace alignment loss: 0 in-span, 1 orthogonal, scale-invariant
    torch.manual_seed(99)
    q = torch.linalg.qr(torch.randn(16, 4)).Q
    in_span = q[:, 0:1].T * 3.0
    ortho = (torch.eye(16) - q @ q.T) @ torch.randn(16, 1)
    ortho = ortho.T
    zeros = torch.zeros_like(in_span)
    assert gips_subspace_alignment_loss(in_span, zeros, q).item() == pytest.approx(0.0, abs=1e-5)
    assert gips_subspace_alignment_loss(ortho, zeros, q).item() == pytest.approx(1.0, abs=1e-5)
    mix = in_span + ortho
    l1 = gips_subspace_alignment_loss(mix, zeros, q).item()
    l2 = gips_subspace_alignment_loss(mix * 7.5, zeros, q).item()
    assert l1 == pytest.approx(l2, rel=1e-5)

    # 3. Pair index checks doc_id and assigns tier weights
    rows = [
        {"passage_id": "h1", "document_id": "d1", "label": 0, "split": "train"},
        {"passage_id": "h2", "document_id": "d2", "label": 0, "split": "train"},
        {
            "passage_id": "a1",
            "source_passage_id": "h1",
            "document_id": "d1",
            "label": 1,
            "split": "train",
            "model_name": "m1",
            "intervention_type": "g_independent",
        },
        {
            "passage_id": "a2",
            "source_passage_id": "h2",
            "document_id": "d2",
            "label": 1,
            "split": "train",
            "model_name": "m2",
            "intervention_type": "p_medium",
        },
    ]
    pidx = build_train_pair_index(rows)
    assert pidx == [(2, 0, 1.0), (3, 1, 2.0)]
    bad_rows = list(rows)
    bad_rows[3] = dict(bad_rows[3], document_id="wrong_doc")
    with pytest.raises(ValueError, match="document_id"):
        build_train_pair_index(bad_rows)

    # 4. Output GIPS basis produces orthonormal [D, rank] matrix (>=rank pairs per generator)
    vals = torch.randn(9, 32)
    q_out = output_gips_basis_from_means(
        vals, [0, 1, 2, 0, 1, 2], np.array(["m1", "m1", "m1", "m2", "m2", "m2"]), rank=2
    )
    assert q_out.shape == (32, 2)
    assert torch.allclose(q_out.T @ q_out, torch.eye(2), atol=1e-4)

    # 5. BinaryPEFTDetector return_repr & 1-epoch smoke train for R16/R16a/R16b
    q_tiny = torch.linalg.qr(torch.randn(32, 4)).Q
    dev_rows = [
        {"passage_id": "dh", "document_id": "dd", "label": 0, "split": "dev"},
        {
            "passage_id": "da",
            "document_id": "dd",
            "label": 1,
            "split": "dev",
            "model_name": "m1",
            "intervention_type": "p_heavy",
        },
    ]
    toks = [torch.tensor([1, 2, 3]), torch.tensor([4, 5]), torch.tensor([2, 3, 4]), torch.tensor([5, 6])]
    datasets = {
        "train": (toks, None),
        "dev": (toks[:2], None),
        "test": (toks[:2], None),
    }
    groups = {"train": rows, "dev": dev_rows, "test": dev_rows}
    args = SimpleNamespace(batch_size=2, epochs=1)
    for mode, alpha, lam in (
        ("gips_pair_ft", 0.5, 0.25),
        ("pair_only_ft", 0.5, 0.0),
        ("gips_only_ft", 0.0, 0.25),
    ):
        model = BinaryPEFTDetector(TinyEncoder(), mode)
        ids = torch.tensor([[1, 2, 0], [3, 4, 5]])
        logits, rep = model(ids, ids.ne(0).long(), return_repr=True)
        assert logits.shape == (2,) and rep.shape == (2, 32)
        run_dir = tmp_path / mode
        run_dir.mkdir()
        scores, hist = train_neural(
            model,
            datasets,
            groups,
            0,
            run_dir,
            args,
            lr=1e-3,
            pair_index=pidx,
            q_out=q_tiny,
            pair_alpha=alpha,
            gips_lambda=lam,
            pair_batch_size=2,
        )
        assert len(scores["dev"]) == 2 and hist["pair_alpha"] == alpha and hist["gips_lambda"] == lam


class TinyCausalEncoder(nn.Module):
    def __init__(self, n_layers=3, hidden=32):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden, num_hidden_layers=n_layers)
        self.emb = nn.Embedding(64, hidden)
        self.layers = nn.ModuleList(
            [
                nn.ModuleDict({k: nn.Linear(hidden, hidden) for k in ("q_proj", "k_proj", "v_proj", "o_proj")})
                for _ in range(n_layers)
            ]
        )

    def forward(self, input_ids, attention_mask):
        x = self.emb(input_ids)
        for layer in self.layers:
            x = x + sum(proj(x) for proj in layer.values()) / 4
        return SimpleNamespace(last_hidden_state=x)


def test_qwen_teacher_and_ca_peft_kd(tmp_path):
    # 1. QwenBinaryDetector modes: frozen_linear, lora, dora
    ids = torch.tensor([[1, 2, 3, 0], [4, 5, 6, 7]])
    mask = ids.ne(0).long()
    param_counts = {}
    for mode in ("frozen_linear", "lora", "dora"):
        m = QwenBinaryDetector(
            TinyCausalEncoder(n_layers=3, hidden=32),
            mode,
            num_layers=2,
            rank=4,
            grad_checkpointing=False,
        )
        logits = m(ids, mask)
        assert logits.shape == (2,) and torch.isfinite(logits).all()
        nn.functional.binary_cross_entropy_with_logits(logits, torch.tensor([0.0, 1.0])).backward()
        trainable = [p for p in m.parameters() if p.requires_grad]
        assert trainable and all(p.grad is not None and torch.isfinite(p.grad).all() for p in trainable)
        param_counts[mode] = sum(p.numel() for p in trainable)
    assert param_counts["frozen_linear"] < param_counts["lora"] < param_counts["dora"]

    # 2. binary_kl_distill_loss == 0 when student == teacher, > 0 otherwise
    t = torch.tensor([-2.0, 0.5, 3.0])
    assert binary_kl_distill_loss(t, t, temperature=2.0).item() == pytest.approx(0.0, abs=1e-5)
    assert binary_kl_distill_loss(t + 1.5, t, temperature=2.0).item() > 0.0

    # 3. paired_delta_kd_loss: 0 when shifts match, weighted by w_P=2.0
    s_ai = torch.tensor([2.0, 3.0])
    s_h = torch.tensor([-1.0, 0.0])
    t_ai = torch.tensor([2.0, 1.0])
    t_h = torch.tensor([-1.0, -2.0])
    w = torch.tensor([1.0, 2.0])
    assert paired_delta_kd_loss(s_ai, s_h, t_ai, t_h, w, temperature=2.0).item() == pytest.approx(0.0, abs=1e-5)
    assert paired_delta_kd_loss(s_ai + 2.0, s_h, t_ai, t_h, w, temperature=2.0).item() > 0.0

    # 4. Short-span 2-sentence truncation
    txt = "Câu một rất dài. Câu hai cũng ổn. Câu ba bị cắt."
    assert truncate_to_first_n_sentences(txt, n=2) == "Câu một rất dài. Câu hai cũng ổn."
    row = {"text": txt, "text_wseg": "Câu_một rất dài. Câu_hai cũng ổn. Câu_ba bị cắt.", "word_count": 12}
    short_row = truncate_row_for_short_eval(row, n=2)
    assert short_row["text"] == "Câu một rất dài. Câu hai cũng ổn."
    assert "Câu_ba" not in short_row["text_wseg"]

    # 5. AllLayerDoRAPhoBERT injects into ALL 5 layers * 3 = 15 projections
    enc = TinyEncoder()
    enc.config.num_hidden_layers = 5
    all_dora = AllLayerDoRAPhoBERT(enc, rank=4, seed=42)
    assert len(all_dora.adapters) == 15

    # 6. 1-epoch smoke train_distill
    rows = [
        {"passage_id": "h1", "document_id": "d1", "label": 0, "split": "train"},
        {"passage_id": "h2", "document_id": "d2", "label": 0, "split": "train"},
        {"passage_id": "a1", "source_passage_id": "h1", "document_id": "d1", "label": 1, "split": "train", "model_name": "m1", "intervention_type": "g_independent"},
        {"passage_id": "a2", "source_passage_id": "h2", "document_id": "d2", "label": 1, "split": "train", "model_name": "m2", "intervention_type": "p_medium"},
    ]
    dev_rows = [
        {"passage_id": "dh", "document_id": "dd", "label": 0, "split": "dev"},
        {"passage_id": "da", "document_id": "dd", "label": 1, "split": "dev", "model_name": "m1", "intervention_type": "p_heavy"},
    ]
    toks = [torch.tensor([1, 2, 3]), torch.tensor([4, 5]), torch.tensor([2, 3, 4]), torch.tensor([5, 6])]
    datasets = {"train": (toks, None), "dev": (toks[:2], None), "test": (toks[:2], None)}
    groups = {"train": rows, "dev": dev_rows, "test": dev_rows}
    pidx = build_train_pair_index(rows)
    teacher_logits = np.array([-3.0, -2.5, 4.0, 1.5], dtype=np.float32)
    s_dir = tmp_path / "distill_smoke"
    s_dir.mkdir()
    scores, hist = train_distill(
        all_dora,
        datasets,
        groups,
        0,
        s_dir,
        SimpleNamespace(batch_size=2, epochs=1),
        lr=1e-3,
        teacher_train_logits=teacher_logits,
        pair_index=pidx,
        pair_batch_size=2,
    )
    assert len(scores["dev"]) == 2 and hist["kd_beta"] == 0.5 and hist["pair_gamma"] == 0.5


def test_paper_qwen_kd_package_helpers():
    import importlib.util
    from pathlib import Path

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "binary" / "build_paper_qwen_kd_package.py"
    spec = importlib.util.spec_from_file_location("build_paper_qwen_kd_package", script_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    counts, pct = mod.compute_row_normalized_confusion([0, 0, 1, 1, 1], [-1.0, 0.5, 2.0, 0.1, -0.2], threshold=0.0)
    assert counts.tolist() == [[1, 1], [1, 2]]
    assert np.allclose(pct.sum(axis=1), [100.0, 100.0])
    assert pct[0, 0] == pytest.approx(50.0)
    assert pct[1, 1] == pytest.approx(200.0 / 3.0)

    tex = mod.format_booktabs_table(
        ["Model", "F1"],
        [["S3", r"\textbf{0.9574}"], ["R04", "0.9439"]],
        "lr",
        "Sample caption.",
        "tab:sample",
    )
    assert r"\toprule" in tex and r"\midrule" in tex and r"\bottomrule" in tex
    assert r"\textbf{0.9574}" in tex


def test_fast_detect_gpt_and_hybrid_distill(tmp_path):
    from types import SimpleNamespace

    from src.binary.distill import train_distill
    from src.binary.fast_detect_gpt import compute_fast_detect_scores_from_logits

    # 1. Verify Fast-DetectGPT assigns higher curvature & log-prob to expected peaky tokens
    torch.manual_seed(0)
    bsz, seq_len, vocab = 2, 5, 10
    ids = torch.tensor([[1, 2, 3, 4, 0], [1, 2, 3, 4, 5]], dtype=torch.long)
    mask = torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 1, 1]], dtype=torch.long)
    logits_peaky = torch.full((bsz, seq_len, vocab), -4.0)
    # Row 0: observed next tokens match peaky argmax -> high curvature & high log-prob
    for t in range(seq_len - 1):
        logits_peaky[0, t, ids[0, t + 1]] = 4.0
        # Row 1: observed next tokens miss the peak -> low curvature & low log-prob
        logits_peaky[1, t, (ids[1, t + 1] + 1) % vocab] = 4.0
    curv, lp = compute_fast_detect_scores_from_logits(logits_peaky, ids, mask)
    assert curv.shape == (2,) and lp.shape == (2,)
    assert np.all(np.isfinite(curv)) and np.all(np.isfinite(lp))
    assert curv[0] > curv[1] and lp[0] > lp[1]

    # Verify padding token logits have zero effect on row 0
    logits_pad_changed = logits_peaky.clone()
    logits_pad_changed[0, 3, :] = 10.0  # predicts position 4 which has attention_mask == 0
    curv2, lp2 = compute_fast_detect_scores_from_logits(logits_pad_changed, ids, mask)
    assert curv2[0] == pytest.approx(curv[0], abs=1e-5)
    assert lp2[0] == pytest.approx(lp[0], abs=1e-5)

    # 2. Verify HybridTFIDFPhoBERT runs 1-epoch train_distill with 256-dim features + pairs
    rows = [
        {"passage_id": "h1", "document_id": "d1", "label": 0, "split": "train"},
        {"passage_id": "h2", "document_id": "d2", "label": 0, "split": "train"},
        {"passage_id": "a1", "source_passage_id": "h1", "document_id": "d1", "label": 1, "split": "train", "model_name": "m1", "intervention_type": "g_independent"},
        {"passage_id": "a2", "source_passage_id": "h2", "document_id": "d2", "label": 1, "split": "train", "model_name": "m2", "intervention_type": "p_medium"},
    ]
    dev_rows = [
        {"passage_id": "dh", "document_id": "dd", "label": 0, "split": "dev"},
        {"passage_id": "da", "document_id": "dd", "label": 1, "split": "dev", "model_name": "m1", "intervention_type": "p_heavy"},
    ]
    toks = [torch.tensor([1, 2, 3]), torch.tensor([4, 5]), torch.tensor([2, 3, 4]), torch.tensor([5, 6])]
    feats_tr = torch.randn(4, 256)
    feats_dv = torch.randn(2, 256)
    datasets = {"train": (toks, feats_tr), "dev": (toks[:2], feats_dv), "test": (toks[:2], feats_dv)}
    groups = {"train": rows, "dev": dev_rows, "test": dev_rows}
    pidx = build_train_pair_index(rows)
    teacher_logits = np.array([-3.0, -2.5, 4.0, 1.5], dtype=np.float32)
    h_model = HybridTFIDFPhoBERT(TinyEncoder(), feature_dim=256)
    s_dir = tmp_path / "hybrid_distill_smoke"
    s_dir.mkdir()
    scores, hist = train_distill(
        h_model,
        datasets,
        groups,
        0,
        s_dir,
        SimpleNamespace(batch_size=2, epochs=1),
        lr=1e-3,
        teacher_train_logits=teacher_logits,
        pair_index=pidx,
        pair_batch_size=2,
    )
    assert len(scores["dev"]) == 2 and np.all(np.isfinite(scores["dev"]))
    assert hist["kd_beta"] == 0.5 and hist["pair_gamma"] == 0.5
