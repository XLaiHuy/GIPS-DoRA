# Draft Comparison: R16 GIPS-PairPhoBERT vs S3 CA-PEFT-KD

| Criterion | Draft 1: R16 GIPS-PairPhoBERT | Draft 2: S3 CA-PEFT-KD (Recommended) |
| --- | --- | --- |
| Registered PEFT Alignment | SVD subspace + paired loss (no PEFT adapter) | Qwen2.5-3B DoRA Teacher + PhoBERT-v2 KD |
| Run Host / Fairness | ai1 RTX 4060 Ti (1-suite) | A100-80GB (co-located R01–R05, 4 suites) |
| Standard Unseen F1 (Best-Dev) | 0.9588 | 0.9574 |
| Standard Unseen F1 (3-Seed) | 0.9577 ± 0.0026 | 0.9542 ± 0.0029 |
| AUROC (Best-Dev) | 0.9932 | 0.9929 |
| AI Paraphrase Recall (P) | 0.8472 | 0.8444 |
| Δ F1 vs R04 (10k Bootstrap) | +0.0006 (p=0.7697) | +0.0135 (p=0.0004) |
| Δ F1 vs R05 (10k Bootstrap) | +0.0126 (p=0.0002) | +0.0070 (p=0.0026) |
| Compression / Speedup | 1.0× (PhoBERT-only) | 22.97× smaller / 18.48× faster vs T2 |
| Hard Benchmarks Audited | Standard + 2-Seen OOD | Standard + Hard-Para + Short-2Sent + Adv-Hum. |

Note: R16 and S3 were trained on separate hardware (ai1 vs A100), so Δ F1 comparisons use each suite's own co-located R04/R05 baselines.
