"""Evaluate margins/logits with fixed zero or Dev-calibrated decision thresholds."""

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score, roc_curve

from . import OOD, STRESS


def metrics(labels, scores, *, threshold=0.0):
    y, scores = np.asarray(labels), np.asarray(scores)
    pred = scores >= threshold
    fpr, tpr, _ = roc_curve(y, scores, drop_intermediate=False)
    return {
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "accuracy": float(np.mean(pred == y)),
        "human_acc": float(np.mean(~pred[y == 0])),
        "auroc": float(roc_auc_score(y, scores)),
        **{f"tpr_at_{pct}pct_fpr": float(tpr[fpr <= pct / 100].max()) for pct in (1, 5)},
    }


def per_generator_metrics(rows, scores, *, threshold=0.0):
    """Evaluate each AI generator paired against all Human rows, then average equally."""
    y = np.array([r["label"] for r in rows])
    names = np.array([r.get("model_name") for r in rows], dtype=object)
    arr = np.asarray(scores)
    per_generator = {}
    for name in sorted(set(names[y == 1])):
        keep = (y == 0) | (names == name)
        per_generator[name] = metrics(y[keep], arr[keep], threshold=threshold)
    if not per_generator:
        raise ValueError("Missing positive AI generator rows")
    keys = next(iter(per_generator.values())).keys()
    mean = {k: float(np.mean([m[k] for m in per_generator.values()])) for k in keys}
    return per_generator, mean


def find_best_dev_threshold(dev_rows, dev_scores, *, n_points=199):
    """Choose decision threshold on Seen Dev only, maximizing equal-weight Macro-F1."""
    y = np.asarray([r["label"] for r in dev_rows], dtype=np.int8)
    names = np.asarray([r.get("model_name") for r in dev_rows], dtype=object)
    scores = np.asarray(dev_scores, dtype=np.float64)
    uniq_gens = sorted(set(names[y == 1]))
    if not uniq_gens or not np.any(y == 0):
        raise ValueError("Dev rows must contain Human and at least one AI generator")
    lo, hi = np.percentile(scores, [5, 95])
    grid = np.unique(np.concatenate(([0.0], np.linspace(lo, hi, n_points))))
    s_h = np.sort(scores[y == 0])
    n_h = len(s_h)
    fp = n_h - np.searchsorted(s_h, grid, side="left")
    tn = n_h - fp
    total_f1 = np.zeros_like(grid, dtype=np.float64)
    for name in uniq_gens:
        s_g = np.sort(scores[(y == 1) & (names == name)])
        n_g = len(s_g)
        fn = np.searchsorted(s_g, grid, side="left")
        tp = n_g - fn
        denom_pos = 2 * tp + fp + fn
        denom_neg = 2 * tn + fp + fn
        f1_pos = np.where(denom_pos > 0, (2 * tp) / np.maximum(denom_pos, 1), 0.0)
        f1_neg = np.where(denom_neg > 0, (2 * tn) / np.maximum(denom_neg, 1), 0.0)
        total_f1 += 0.5 * (f1_pos + f1_neg)
    mean_f1 = total_f1 / len(uniq_gens)
    # Break exact ties in favor of the threshold closest to 0.0.
    order = np.lexsort((np.abs(grid), -mean_f1))
    return float(grid[order[0]])


def dev_equal_macro_f1(dev_rows, dev_scores, *, threshold=0.0):
    """Apples-to-apples Seen Dev selection score: equal-weight mean across Seen LLMs."""
    _, mean = per_generator_metrics(dev_rows, dev_scores, threshold=threshold)
    return mean["macro_f1"]


def _fast_equal_gen_macro_f1(y, pred, gen_codes, n_gens):
    f1s = []
    h_mask = y == 0
    for g in range(n_gens):
        m = h_mask | ((y == 1) & (gen_codes == g))
        yg = y[m]
        pg = pred[m]
        if not yg.any() or yg.all():
            return None
        tp = int(np.sum((yg == 1) & (pg == 1)))
        tn = int(np.sum((yg == 0) & (pg == 0)))
        fp = int(np.sum((yg == 0) & (pg == 1)))
        fn = int(np.sum((yg == 1) & (pg == 0)))
        f1_pos = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        f1_neg = (2 * tn) / (2 * tn + fp + fn) if (2 * tn + fp + fn) else 0.0
        f1s.append(0.5 * (f1_pos + f1_neg))
    return float(np.mean(f1s))


def document_cluster_bootstrap(
    doc_ids,
    labels,
    model_names,
    scores_a,
    scores_b,
    *,
    threshold_a=0.0,
    threshold_b=0.0,
    n_resamples=10000,
    seed=42,
):
    """Two-sided paired document-cluster bootstrap on equal-weight generator Macro-F1."""
    doc_arr = np.asarray(doc_ids, dtype=object)
    y = np.asarray(labels, dtype=np.int8)
    names = np.asarray(model_names, dtype=object)
    pred_a = (np.asarray(scores_a) >= threshold_a).astype(np.int8)
    pred_b = (np.asarray(scores_b) >= threshold_b).astype(np.int8)
    if not (len(doc_arr) == len(y) == len(names) == len(pred_a) == len(pred_b)):
        raise ValueError("Bootstrap input arrays must share length")

    uniq_gens = sorted(set(names[y == 1]))
    gen_map = {g: i for i, g in enumerate(uniq_gens)}
    gen_codes = np.array([gen_map.get(n, -1) if lbl == 1 else -1 for n, lbl in zip(names, y)], dtype=np.int16)
    n_gens = len(uniq_gens)

    uniq_docs = sorted(set(doc_arr))
    doc_indices = [np.flatnonzero(doc_arr == d) for d in uniq_docs]
    n_docs = len(uniq_docs)
    if n_docs < 2 or n_gens < 1:
        raise ValueError("Need at least 2 document clusters and 1 generator")

    # Precompute per-document confusion counts per generator for O(n_docs * n_gens) fast resampling
    def doc_counts(pred):
        tp = np.zeros((n_docs, n_gens), dtype=np.int32)
        fn = np.zeros((n_docs, n_gens), dtype=np.int32)
        tn = np.zeros(n_docs, dtype=np.int32)
        fp = np.zeros(n_docs, dtype=np.int32)
        for di, idxs in enumerate(doc_indices):
            yd = y[idxs]
            pd = pred[idxs]
            hd = yd == 0
            tn[di] = int(np.sum(hd & (pd == 0)))
            fp[di] = int(np.sum(hd & (pd == 1)))
            ai_idx = idxs[~hd]
            for gi in range(n_gens):
                gm = gen_codes[ai_idx] == gi
                if np.any(gm):
                    pg = pred[ai_idx[gm]]
                    tp[di, gi] = int(np.sum(pg == 1))
                    fn[di, gi] = int(np.sum(pg == 0))
        return tp, fn, tn, fp

    tp_a, fn_a, tn_a, fp_a = doc_counts(pred_a)
    tp_b, fn_b, tn_b, fp_b = doc_counts(pred_b)

    obs_a = _fast_equal_gen_macro_f1(y, pred_a, gen_codes, n_gens)
    obs_b = _fast_equal_gen_macro_f1(y, pred_b, gen_codes, n_gens)
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(n_resamples):
        w = rng.integers(0, n_docs, size=n_docs)
        s_tp_a, s_fn_a = tp_a[w].sum(axis=0), fn_a[w].sum(axis=0)
        s_tn_a, s_fp_a = int(tn_a[w].sum()), int(fp_a[w].sum())
        s_tp_b, s_fn_b = tp_b[w].sum(axis=0), fn_b[w].sum(axis=0)
        s_tn_b, s_fp_b = int(tn_b[w].sum()), int(fp_b[w].sum())
        if (s_tn_a + s_fp_a) == 0 or np.any((s_tp_a + s_fn_a) == 0):
            continue
        f1_pos_a = np.where((2 * s_tp_a + s_fp_a + s_fn_a) > 0, 2 * s_tp_a / np.maximum(2 * s_tp_a + s_fp_a + s_fn_a, 1), 0.0)
        f1_neg_a = np.where((2 * s_tn_a + s_fp_a + s_fn_a) > 0, 2 * s_tn_a / np.maximum(2 * s_tn_a + s_fp_a + s_fn_a, 1), 0.0)
        f1_pos_b = np.where((2 * s_tp_b + s_fp_b + s_fn_b) > 0, 2 * s_tp_b / np.maximum(2 * s_tp_b + s_fp_b + s_fn_b, 1), 0.0)
        f1_neg_b = np.where((2 * s_tn_b + s_fp_b + s_fn_b) > 0, 2 * s_tn_b / np.maximum(2 * s_tn_b + s_fp_b + s_fn_b, 1), 0.0)
        deltas.append(float(0.5 * (f1_pos_a + f1_neg_a).mean() - 0.5 * (f1_pos_b + f1_neg_b).mean()))

    if not deltas:
        raise ValueError("All bootstrap resamples were degenerate")
    arr = np.asarray(deltas, dtype=np.float64)
    low, high = np.percentile(arr, [2.5, 97.5])
    p_pos = (np.sum(arr >= 0.0) + 1) / (len(arr) + 1)
    p_neg = (np.sum(arr <= 0.0) + 1) / (len(arr) + 1)
    p_value = float(min(1.0, 2.0 * min(p_pos, p_neg)))
    return {
        "n_clusters": n_docs,
        "n_resamples": len(arr),
        "delta_observed": float(obs_a - obs_b),
        "delta_mean": float(arr.mean()),
        "ci_95": [float(low), float(high)],
        "p_value": p_value,
    }


def evaluate(groups, scores, retention=None, *, calibrate_on_dev=False):
    for key in ("dev", "test", STRESS, OOD):
        values = np.asarray(scores[key])
        if values.shape != (len(groups[key]),) or not values.size or not np.isfinite(values).all():
            raise ValueError(f"Invalid scores for {key}")
    threshold = (
        find_best_dev_threshold(groups["dev"], scores["dev"]) if calibrate_on_dev else 0.0
    )
    dev_seen_pooled = metrics(
        [r["label"] for r in groups["dev"]], scores["dev"], threshold=threshold
    )
    dev_per_gen, dev_equal = per_generator_metrics(
        groups["dev"], scores["dev"], threshold=threshold
    )
    dev = dev_equal

    test = groups["test"]
    y = np.array([r["label"] for r in test])
    test_scores = np.asarray(scores["test"])
    per_generator, mean = per_generator_metrics(test, test_scores, threshold=threshold)
    mean.update(unseen_test_f1=mean["macro_f1"], unseen_acc=mean["accuracy"])

    ai_breakdown = {}
    if all("intervention_type" in r for r, label in zip(test, y, strict=True) if label == 1):
        tiers = np.array([r.get("intervention_type", "") for r in test], dtype=object)
        per_tier = {}
        for tier in ("g_independent", "p_heavy", "p_medium"):
            mask = (y == 1) & (tiers == tier)
            if mask.any():
                per_tier[tier] = {
                    "count": int(mask.sum()),
                    "ai_recall": float(np.mean(test_scores[mask] >= threshold)),
                }
        gen_mask = (y == 1) & (tiers == "g_independent")
        para_mask = (y == 1) & np.isin(tiers, ["p_heavy", "p_medium"])
        if gen_mask.any():
            ai_breakdown["ai_generated_recall"] = float(np.mean(test_scores[gen_mask] >= threshold))
        if para_mask.any():
            ai_breakdown["ai_paraphrased_recall"] = float(
                np.mean(test_scores[para_mask] >= threshold)
            )
        if per_tier:
            ai_breakdown["per_tier_ai_recall"] = per_tier

    stress = np.array([r["split"] == "test" for r in groups[STRESS]])
    if not stress.any():
        raise ValueError("Missing Test p_light rows")
    return {
        "decision_threshold": float(threshold),
        "dev_seen": dev,
        "dev_seen_pooled": dev_seen_pooled,
        "dev_per_generator": dev_per_gen,
        "test_unseen_mean": mean,
        "seen_to_unseen_drop": dev["macro_f1"] - mean["macro_f1"],
        "per_generator_ood": per_generator,
        "ai_breakdown": ai_breakdown,
        "low_fpr_safety": {k: v for k, v in mean.items() if k.startswith("tpr_")},
        "stress_test_p_light": {
            "count": int(stress.sum()),
            "ai_recall": float(np.mean(np.asarray(scores[STRESS])[stress] >= threshold)),
        },
        "non_cs_ood": {
            "count": len(groups[OOD]),
            "human_acc": float(np.mean(np.asarray(scores[OOD]) < threshold)),
        },
        "r_gips_retained": retention,
    }
